"""
engine.py - shared logic for EarlyNewsChecker.

Everything that decides what a "signal" is lives here, so the live scanner,
the historical backfill and training all build signals the same way:

  posts -> tickers -> clusters -> features -> (model) -> alert decision
  signal time -> next regular-hours entry price -> returns -> up/down/flat label

All times are stored as UTC ISO strings and every market-hours decision is made
in America/New_York with the NYSE calendar (holidays and early closes included).
Price movement is only ever used to LABEL a signal after the fact, never to
create or alert on one.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd
import requests

log = logging.getLogger("engine")

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

# --------------------------------------------------------------------------
# Paths and settings
# --------------------------------------------------------------------------
DATA_DIR = "dataset"
SIGNALS_CSV = os.path.join(DATA_DIR, "signals.csv")
OUTCOMES_CSV = os.path.join(DATA_DIR, "outcomes.csv")
BACKFILL_LOG_CSV = os.path.join(DATA_DIR, "backfill_log.csv")
TICKERS_CSV = os.path.join(DATA_DIR, "valid_tickers.csv")
STATE_JSON = os.path.join(DATA_DIR, "state.json")
MODEL_DIR = "model"
MODEL_PKL = os.path.join(MODEL_DIR, "model.pkl")
METRICS_JSON = os.path.join(MODEL_DIR, "metrics.json")

HTTP_HEADERS = {"User-Agent": "EarlyNewsChecker/2.0 (research scanner)"}


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# Cluster rules (the brief): >=2 posts in 60 min, or one post with real
# engagement AND comments that mostly agree with it.
CLUSTER_WINDOW_MIN = int(env_float("CLUSTER_WINDOW_MIN", 60))
MIN_POSTS = int(env_float("MIN_POSTS", 2))
SINGLE_MIN_SCORE = int(env_float("SINGLE_MIN_SCORE", 150))
SINGLE_MIN_COMMENTS = int(env_float("SINGLE_MIN_COMMENTS", 60))
SINGLE_MIN_AGREEMENT = env_float("SINGLE_MIN_AGREEMENT", 0.6)
# A cluster must be unusual for THAT ticker: posts in the window must be at
# least this many times the ticker's normal hourly rate.
MIN_BASELINE_RATIO = env_float("MIN_BASELINE_RATIO", 3.0)
# Label: a move of at least this % at the label horizon counts as up/down.
MOVE_THRESHOLD_PCT = env_float("MOVE_THRESHOLD_PCT", 3.0)
LABEL_HORIZON = os.getenv("LABEL_HORIZON", "ret_eod")  # ret_60m | ret_eod | ret_1d

SIGNAL_FIELDS = [
    "signal_id", "origin", "is_synthetic", "ticker", "signal_utc", "first_post_utc",
    "last_post_utc", "n_posts", "n_sources", "n_subreddits", "sources",
    "score_max", "score_sum", "comments_max", "comments_sum",
    "sentiment_mean", "sentiment_pos_share", "sentiment_neg_share",
    "comment_agreement", "comments_sampled",
    "baseline_per_hour", "baseline_ratio",
    "cat_earnings", "cat_guidance", "cat_analyst", "cat_contract", "cat_fda",
    "cat_government", "cat_legal", "cat_product", "cat_exec", "cat_crisis",
    "cat_merger", "cat_offering", "has_primary_source",
    "et_hour", "et_weekday", "in_market_hours",
    "rule", "model_prob", "alerted", "titles", "links", "post_ids",
]
OUTCOME_FIELDS = [
    "signal_id", "ticker", "entry_utc", "entry_price", "price_resolution",
    "ret_60m", "ret_eod", "ret_1d", "max_up_1d", "max_down_1d",
    "status", "computed_utc",
]
BACKFILL_LOG_FIELDS = [
    "run_utc", "day", "subreddit", "archive", "posts_fetched", "posts_in_range",
    "posts_with_ticker", "signals", "note",
]


# --------------------------------------------------------------------------
# Time and market calendar
# --------------------------------------------------------------------------
def utc_now() -> datetime:
    return datetime.now(UTC)


def to_utc(x) -> datetime:
    """Accept epoch seconds, ISO strings or datetimes; return aware UTC."""
    if isinstance(x, datetime):
        return x.replace(tzinfo=UTC) if x.tzinfo is None else x.astimezone(UTC)
    if isinstance(x, (int, float)):
        return datetime.fromtimestamp(float(x), tz=UTC)
    ts = pd.Timestamp(str(x))
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC").to_pydatetime()


def iso(dt: datetime) -> str:
    return to_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


@lru_cache(maxsize=8)
def _schedule(year: int) -> pd.DataFrame:
    import pandas_market_calendars as mcal

    cal = mcal.get_calendar("NYSE")
    return cal.schedule(start_date=f"{year}-01-01", end_date=f"{year}-12-31")


def sessions_between(start: datetime, end: datetime) -> pd.DataFrame:
    """NYSE sessions (market_open, market_close in UTC) overlapping [start, end]."""
    start, end = to_utc(start), to_utc(end)
    frames = [_schedule(y) for y in range(start.year, end.year + 2)]
    s = pd.concat(frames)
    return s[(s["market_close"] >= pd.Timestamp(start)) & (s["market_open"] <= pd.Timestamp(end) + pd.Timedelta(days=7))]


def market_session_at(t: datetime):
    """(open, close) of the session containing t, or None if the market is closed."""
    t = pd.Timestamp(to_utc(t))
    s = sessions_between(t - timedelta(days=1), t)
    hit = s[(s["market_open"] <= t) & (s["market_close"] > t)]
    if hit.empty:
        return None
    row = hit.iloc[0]
    return row["market_open"].to_pydatetime(), row["market_close"].to_pydatetime()


def is_market_open(t: datetime | None = None) -> bool:
    return market_session_at(t or utc_now()) is not None


def next_session_open(t: datetime):
    """First regular-hours moment >= t, plus that session's close."""
    t = pd.Timestamp(to_utc(t))
    cur = market_session_at(t)
    if cur:
        return t.to_pydatetime(), cur[1]
    s = sessions_between(t, t + timedelta(days=10))
    nxt = s[s["market_open"] >= t].iloc[0]
    return nxt["market_open"].to_pydatetime(), nxt["market_close"].to_pydatetime()


def following_session(after_close: datetime):
    s = sessions_between(after_close, to_utc(after_close) + timedelta(days=10))
    nxt = s[s["market_open"] > pd.Timestamp(to_utc(after_close))].iloc[0]
    return nxt["market_open"].to_pydatetime(), nxt["market_close"].to_pydatetime()


# --------------------------------------------------------------------------
# Tickers
# --------------------------------------------------------------------------
NASDAQ_LISTED = "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt"
OTHER_LISTED = "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt"
SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"

# Upper-case words that are also real tickers but almost always mean the word.
# A bare mention of these is ignored; a $cashtag still counts.
AMBIGUOUS = set("""
A AI ALL AM AN ANY ARE AS AT BE BIG BIT BOX BY CAN CAR CASH CC CEO CFO CPI DD DO EDIT EOD EPS
ETF EV EVER FAST FOR FUN GAIN GDP GO GOOD HAS HE HOLD HOPE IM IN IPO IS IT IV KEY LIFE LOL LOVE
LOW MAN MAX ME MOM NEW NEXT NICE NOW OF ON ONE OPEN OR OUT PE PLAY POST PUMP REAL RH RSI RUN
SAFE SEE SELL SO STAY SUB TA TECH THE TO TOP TRUE TV TWO UK UP US USA VS WELL WIN WOW YOLO YOU
FUD FOMO ATH DTE OTM ITM IMO TLDR WSB SEC FDA FED CPI PPI ER PT BULL BEAR MOON APE GG OP NFT
""".split())

# Tickers that are also English words (SAY, ZONE, COIN, OPEN...) only count as
# a $cashtag or by company name, unless they are well-known stock acronyms here.
KNOWN_BARE = set("""
AMD AMC IBM UBER META DIS BAC GE MU BA INTC AAPL MSFT AMZN GOOGL GOOG NVDA TSLA NFLX PLTR GME SMCI
CRWV CRWD AVGO ORCL CRM WMT PFE MRNA LLY NVO UNH RIVN LCID SOFI SNOW JPM GS MS WFC XOM CVX KO PEP
MCD NKE SBUX TGT COST HD LOW QCOM TXN ARM ASML TSM SHOP PYPL SQ ABNB DASH RDDT HIMS ASTS RKLB LUNR
""".split())
COMMON_WORD_ZIPF = 3.0


@lru_cache(maxsize=20000)
def _is_common_word(tok: str) -> bool:
    try:
        from wordfreq import zipf_frequency
    except ImportError:  # fall back to the hand list only
        return False
    return zipf_frequency(tok.lower(), "en") >= COMMON_WORD_ZIPF


def bare_ok(tok: str) -> bool:
    if tok in KNOWN_BARE:
        return True
    return tok not in AMBIGUOUS and not _is_common_word(tok)


# Index ETFs are market chatter, not single-stock catalysts.
EXCLUDE = {"SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "TQQQ", "SQQQ", "UVXY", "VIX", "SPX"}

NAME_TO_TICKER = {
    "nvidia": "NVDA", "tesla": "TSLA", "apple": "AAPL", "microsoft": "MSFT", "amazon": "AMZN",
    "alphabet": "GOOGL", "google": "GOOGL", "meta platforms": "META", "netflix": "NFLX",
    "advanced micro devices": "AMD", "intel": "INTC", "boeing": "BA", "coreweave": "CRWV",
    "palantir": "PLTR", "super micro": "SMCI", "supermicro": "SMCI", "coinbase": "COIN",
    "crowdstrike": "CRWD", "broadcom": "AVGO", "micron": "MU", "oracle": "ORCL",
    "salesforce": "CRM", "walmart": "WMT", "disney": "DIS", "pfizer": "PFE", "moderna": "MRNA",
    "eli lilly": "LLY", "novo nordisk": "NVO", "unitedhealth": "UNH", "gamestop": "GME",
    "rivian": "RIVN", "lucid": "LCID", "sofi": "SOFI", "robinhood": "HOOD", "snowflake": "SNOW",
}

CASHTAG_RE = re.compile(r"\$([A-Za-z]{1,5}(?:\.[A-Za-z])?)\b")
BARE_RE = re.compile(r"(?<![A-Za-z$])([A-Z]{2,5})(?![A-Za-z])")


def _parse_nasdaq(text: str, col: str) -> list[str]:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("File Creation Time")]
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str)
    if "Test Issue" in df.columns:
        df = df[df["Test Issue"].str.upper() != "Y"]
    if "ETF" in df.columns:
        df = df[df["ETF"].str.upper() != "Y"]
    return df[col].dropna().str.strip().str.upper().tolist()


TICKER_NAMES_JSON = os.path.join(DATA_DIR, "ticker_names.json")
_NAME_GENERIC = set("""the first american america national international global united general new great bank
capital financial group holdings trust royalty royalties energy resources technologies technology therapeutics
pharmaceuticals pharma bio biosciences inc corp company fund income acquisition partners realty properties
industries systems solutions services health healthcare medical communications entertainment brands enterprises
investment investors north south west east pacific atlantic us usa china world one digital data""".split())
_NAME_ALIASES = {"GOOGL": ["google"], "GOOG": ["google"], "META": ["facebook", "instagram"], "BRK.B": ["berkshire"],
                 "XOM": ["exxon"], "JPM": ["jpmorgan", "jp morgan"], "LLY": ["lilly"], "UNH": ["unitedhealth"],
                 "TSM": ["tsmc"], "WMT": ["walmart"], "HD": ["home depot"], "KO": ["coca cola", "coke"],
                 "SMCI": ["supermicro"], "SPCX": ["spacex"]}
_SECURITY_TAIL = re.compile(r"\s+(-\s+.*|american depositary.*|ordinary shares.*|common stock.*|common shares.*|"
                            r"class [a-c]\b.*|units?\b.*|warrants?\b.*|depositary.*|shares of beneficial.*|sponsored ads.*)$", re.I)


def _norm_text(s: str) -> str:
    import unicodedata

    s = "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c))
    s = re.sub(r"[^\x00-\x7f]", " ", s).lower()  # dashes etc. become spaces, accents are dropped
    s = re.sub(r"'s\b", "", s).replace("'", "").replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " " + re.sub(r"\s+", " ", s).strip() + " "


def _name_keys(title: str) -> list[str]:
    """Words that must appear for news to be about this company, e.g. 'apple',
    'or royalties' (two words when the first is short or generic)."""
    w = [x for x in _norm_text(_SECURITY_TAIL.sub("", title)).split()
         if x not in ("inc", "corp", "corporation", "co", "ltd", "plc", "the", "class", "a", "b", "common", "stock")]
    if not w:
        return []
    keys = [" ".join(w[:2]), " ".join(w[:3])] if len(w) > 1 else []
    if (len(w[0]) >= 4 or len(w) == 1) and w[0] not in _NAME_GENERIC and len(w[0]) >= 3:
        keys.insert(0, w[0])
    return [k for k in dict.fromkeys(keys) if k]


def ticker_names(max_age_days: float = 7) -> dict[str, list[str]]:
    """ticker -> name keys, from SEC's list (NASDAQ lists as fallback). Cached."""
    if os.path.exists(TICKER_NAMES_JSON) and time.time() - os.path.getmtime(TICKER_NAMES_JSON) < max_age_days * 86400:
        with open(TICKER_NAMES_JSON, encoding="utf-8") as f:
            return json.load(f)
    titles: dict[str, list[str]] = {}
    try:
        data = http_get(SEC_TICKERS, headers={"User-Agent": "EarlyNewsChecker research admin@example.invalid"}).json()
        for v in data.values():
            titles.setdefault(v["ticker"].upper().replace("-", "."), []).append(v["title"])
    except Exception as e:
        log.warning("SEC names: %s", e)
    try:
        for url, col in ((NASDAQ_LISTED, "Symbol"), (OTHER_LISTED, "ACT Symbol")):
            df = pd.read_csv(io.StringIO(http_get(url).text), sep="|", dtype=str).dropna(subset=[col])
            for t, n in zip(df[col], df["Security Name"]):
                titles.setdefault(t.upper(), []).append(str(n))
    except Exception as e:
        log.warning("NASDAQ names: %s", e)
    out = {t: list(dict.fromkeys(k for n in ns for k in _name_keys(n))) + _NAME_ALIASES.get(t, [])
           for t, ns in titles.items()}
    if out:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(TICKER_NAMES_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f)
    elif os.path.exists(TICKER_NAMES_JSON):
        with open(TICKER_NAMES_JSON, encoding="utf-8") as f:
            return json.load(f)
    return out


def news_is_about(ticker: str, text: str, names: dict[str, list[str]]) -> bool:
    """News feeds sometimes tag the wrong symbol (L'Oreal news on OR, Power Probe
    PLC on PWR). Keep a symbol only if the text names the company or the ticker
    ($T, (T), NYSE: T). Tickers we have no name for are kept."""
    keys = names.get(ticker)
    if not keys:
        return True
    if re.search(r"(\$|\(|\b(?:nyse|nasdaq|amex|nyse american|otc|cboe)\s*:\s*)" + re.escape(ticker) + r"\b",
                 text or "", re.I):
        return True
    if len(ticker) >= 3 and re.search(r"(?<![A-Za-z])" + re.escape(ticker) + r"(?![A-Za-z])", text or ""):
        return True  # written as a word in capitals: "IBM Enters...", "UBS Recovery Plan"
    t = _norm_text(text)
    # whole words; long names may also start a longer word (UnitedHealth -> UnitedHealthcare)
    return any(f" {k} " in t or (len(k) >= 6 and f" {k}" in t) for k in keys)


def refresh_valid_tickers(max_age_days: float = 7) -> set[str]:
    """Listed US common stocks, cached in dataset/valid_tickers.csv."""
    if os.path.exists(TICKERS_CSV):
        age = time.time() - os.path.getmtime(TICKERS_CSV)
        if age < max_age_days * 86400:
            return load_valid_tickers()
    syms: set[str] = set()
    try:
        syms.update(_parse_nasdaq(http_get(NASDAQ_LISTED).text, "Symbol"))
        syms.update(_parse_nasdaq(http_get(OTHER_LISTED).text, "ACT Symbol"))
    except Exception as e:  # fall back to SEC's list
        log.warning("NASDAQ list failed (%s); trying SEC list", e)
        try:
            data = http_get(SEC_TICKERS, headers={"User-Agent": "EarlyNewsChecker research admin@example.invalid"}).json()
            syms.update(v["ticker"].upper() for v in data.values())
        except Exception as e2:
            log.warning("SEC list failed too (%s)", e2)
    if syms:
        os.makedirs(DATA_DIR, exist_ok=True)
        pd.DataFrame({"symbol": sorted(syms)}).to_csv(TICKERS_CSV, index=False)
        return syms
    if os.path.exists(TICKERS_CSV):
        return load_valid_tickers()
    raise RuntimeError("No ticker list available (network failed and no cache)")


def load_valid_tickers() -> set[str]:
    return set(pd.read_csv(TICKERS_CSV, dtype=str)["symbol"].str.upper())


def extract_tickers(text: str, valid: set[str]) -> list[str]:
    """$TSLA always counts; bare TSLA counts unless it is an ambiguous word."""
    if not text:
        return []
    found: list[str] = []
    for m in CASHTAG_RE.finditer(text):
        t = m.group(1).upper()
        if t in valid and t not in EXCLUDE:
            found.append(t)
    for m in BARE_RE.finditer(text):
        t = m.group(1)
        if t in valid and t not in EXCLUDE and bare_ok(t):
            found.append(t)
    low = text.lower()
    for name, t in NAME_TO_TICKER.items():
        if re.search(rf"\b{re.escape(name)}\b", low) and t in valid:
            found.append(t)
    return list(dict.fromkeys(found))


# --------------------------------------------------------------------------
# Sentiment and catalysts (lexicon based; the model learns their weight)
# --------------------------------------------------------------------------
POS_WORDS = [
    "beat", "beats", "crushed", "record", "upgrade", "upgraded", "raises", "raised", "raise guidance",
    "strong", "bullish", "calls", "moon", "mooning", "rocket", "squeeze", "breakout", "undervalued",
    "outperform", "overweight", "buy rating", "approval", "approved", "wins", "awarded", "partnership",
    "surge", "soar", "soars", "rally", "rip", "ripping", "buyback", "tendies", "long",
]
NEG_WORDS = [
    "miss", "missed", "misses", "downgrade", "downgraded", "cut", "cuts", "lowered", "weak", "bearish",
    "puts", "dump", "dumping", "tank", "tanking", "crash", "plunge", "plunges", "collapse", "fraud",
    "lawsuit", "sued", "probe", "investigation", "subpoena", "recall", "halt", "halted", "bankrupt",
    "bankruptcy", "dilution", "offering", "short report", "overvalued", "underperform", "sell rating",
    "bagholder", "bagholding", "layoffs", "resigns", "resigned", "delisting", "warning", "short",
]
CATALYSTS = {
    "cat_earnings": [r"\bearnings\b", r"\beps\b", r"\bq[1-4]\b", "quarterly results", "revenue", "er tonight", "earnings call"],
    "cat_guidance": ["guidance", "outlook", "forecast", "guides", "raises fy", "cuts fy"],
    "cat_analyst": ["upgrade", "downgrade", "price target", r"\bpt\b", "initiates coverage", "initiated", "overweight", "underweight", "outperform", "underperform"],
    "cat_contract": ["contract", "awarded", "deal with", "partnership", "agreement", "order from", "wins"],
    "cat_fda": [r"\bfda\b", "approval", "phase 3", "phase iii", "clinical trial", "pdufa", r"\bcrl\b"],
    "cat_government": ["government", "pentagon", "department of", "white house", "tariff", "sanction", "congress", r"\bdod\b", "export ban"],
    "cat_legal": ["lawsuit", "sued", "probe", "investigation", "subpoena", r"\bdoj\b", r"\bftc\b", "class action", "settlement", "indicted"],
    "cat_product": ["launch", "unveil", "announces", "new product", "release", "rollout"],
    "cat_exec": [r"\bceo\b", r"\bcfo\b", "resign", "steps down", "departure", "appointed", "fired"],
    "cat_crisis": ["crash", "explosion", "fire", "outage", "breach", "hack", "recall", "grounded", "halted", "bankrupt", "fraud", "short report"],
    "cat_merger": ["acquire", "acquisition", "merger", "buyout", "takeover", "to buy"],
    "cat_offering": ["offering", "dilution", "atm program", "secondary", "convertible notes"],
}
PRIMARY_DOMAINS = ("sec.gov", "businesswire.com", "prnewswire.com", "globenewswire.com")

_POS_RE = [re.compile(rf"\b{re.escape(w)}\b") for w in POS_WORDS]
_NEG_RE = [re.compile(rf"\b{re.escape(w)}\b") for w in NEG_WORDS]
_CAT_RE = {k: [re.compile(p if p.startswith(r"\b") else re.escape(p)) for p in v] for k, v in CATALYSTS.items()}


def sentiment(text: str) -> float:
    """-1 (bearish) .. +1 (bullish); 0 when no polar words."""
    t = (text or "").lower()
    p = sum(1 for r in _POS_RE if r.search(t))
    n = sum(1 for r in _NEG_RE if r.search(t))
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def catalysts(text: str) -> dict[str, int]:
    t = (text or "").lower()
    return {k: int(any(r.search(t) for r in rs)) for k, rs in _CAT_RE.items()}


def is_primary_source(url: str) -> bool:
    u = (url or "").lower()
    return any(d in u for d in PRIMARY_DOMAINS) or "://investor." in u or "://ir." in u


def comment_agreement(post_sent: float, comment_texts: list[str]) -> tuple[float, int]:
    """Share of polar comments whose sentiment sign matches the post (or the
    comments' majority sign when the post itself is neutral)."""
    sents = [sentiment(c) for c in comment_texts]
    polar = [s for s in sents if s != 0]
    if not polar:
        return 0.0, len(comment_texts)
    sign = math.copysign(1, post_sent) if post_sent != 0 else math.copysign(1, sum(polar))
    agree = sum(1 for s in polar if math.copysign(1, s) == sign)
    return agree / len(polar), len(comment_texts)


# --------------------------------------------------------------------------
# Posts and clustering
# --------------------------------------------------------------------------
@dataclass
class Post:
    id: str
    source: str            # e.g. reddit/wallstreetbets, rss/prnewswire, sec/8-K
    created_utc: datetime
    title: str
    body: str = ""
    url: str = ""
    score: int = 0
    num_comments: int = 0
    tickers: list[str] = field(default_factory=list)
    comment_texts: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}"


@dataclass
class Cluster:
    ticker: str
    posts: list[Post]
    baseline_per_hour: float = 0.0
    rule: str = ""
    trigger: datetime | None = None  # first moment the rule was met

    @property
    def first(self) -> datetime:
        return min(p.created_utc for p in self.posts)

    @property
    def last(self) -> datetime:
        return max(p.created_utc for p in self.posts)

    @property
    def signal_time(self) -> datetime:
        # The moment the cluster first met the rule - never later information.
        if self.trigger is not None:
            return self.trigger
        ps = sorted(self.posts, key=lambda p: p.created_utc)
        return ps[min(len(ps), MIN_POSTS) - 1].created_utc if self.rule == "multi" else ps[0].created_utc

    def known_at_signal(self) -> list["Post"]:
        t = self.signal_time
        return [p for p in self.posts if p.created_utc <= t]

    @property
    def signal_id(self) -> str:
        return f"{self.ticker}-{int(self.first.timestamp())}"


def build_clusters(posts: Iterable[Post], window_min: int = CLUSTER_WINDOW_MIN) -> list[Cluster]:
    """Group posts per ticker, across ALL sources, into non-overlapping
    clusters: a new post joins the open cluster if it is within `window_min`
    of that cluster's previous post, else it starts a new cluster. Each post
    is used once per ticker; duplicate post ids are dropped."""
    by_t: dict[str, list[Post]] = {}
    seen: set[tuple[str, str]] = set()
    for p in posts:
        for t in p.tickers:
            if (t, p.id) in seen:
                continue
            seen.add((t, p.id))
            by_t.setdefault(t, []).append(p)
    out: list[Cluster] = []
    w = timedelta(minutes=window_min)
    for t, ps in by_t.items():
        ps.sort(key=lambda p: p.created_utc)
        cur: list[Post] = []
        for p in ps:
            if cur and p.created_utc - cur[-1].created_utc > w:
                out.append(Cluster(t, cur))
                cur = []
            cur.append(p)
        if cur:
            out.append(Cluster(t, cur))
    return out


def posts_in_first_window(c: Cluster, window_min: int = CLUSTER_WINDOW_MIN) -> int:
    """Max number of posts inside any `window_min` span of the cluster."""
    ts = sorted(p.created_utc for p in c.posts)
    best, j = 0, 0
    for i in range(len(ts)):
        while ts[i] - ts[j] > timedelta(minutes=window_min):
            j += 1
        best = max(best, i - j + 1)
    return best


def baseline_rate(history: list[datetime], at: datetime, days: int = 7) -> float:
    """Mentions per hour of a ticker over the `days` before `at` (excluding the
    cluster's own hour). Floor of 1 post per 2 days avoids divide-by-zero."""
    lo = at - timedelta(days=days)
    hi = at - timedelta(hours=1)
    n = sum(1 for t in history if lo <= t < hi)
    return max(n / (days * 24), 1 / 48)


def qualifies(c: Cluster) -> str:
    """Return the rule that lets this cluster become a signal, or ''."""
    need = max(MIN_POSTS, MIN_BASELINE_RATIO * c.baseline_per_hour)
    ts = sorted(p.created_utc for p in c.posts)
    j = 0
    for i in range(len(ts)):
        while ts[i] - ts[j] > timedelta(minutes=CLUSTER_WINDOW_MIN):
            j += 1
        if i - j + 1 >= need:
            c.trigger = ts[i]
            return "multi"
    for p in sorted(c.posts, key=lambda p: p.created_utc):
        if p.score >= SINGLE_MIN_SCORE and p.num_comments >= SINGLE_MIN_COMMENTS and p.comment_texts:
            agree, _ = comment_agreement(sentiment(p.text), p.comment_texts)
            if agree >= SINGLE_MIN_AGREEMENT:
                c.trigger = p.created_utc
                return "single_consensus"
    return ""


def burst_clusters(posts: list[Post], ticker: str, history: list[datetime], cooldown_min: int = 180,
                   min_history_days: float = 2.0) -> list[Cluster]:
    """For busy streams (Stocktwits): every moment the 60-minute message count
    first exceeds 3x the ticker's normal rate (and >= MIN_POSTS), with a
    cooldown so one event gives one signal. Uses only past data."""
    ps = sorted({p.id: p for p in posts}.values(), key=lambda p: p.created_utc)
    if not ps or not history:
        return []
    h0 = min(history)
    out, j, last = [], 0, None
    w = timedelta(minutes=CLUSTER_WINDOW_MIN)
    for i, p in enumerate(ps):
        t = p.created_utc
        while t - ps[j].created_utc > w:
            j += 1
        if last and t - last < timedelta(minutes=cooldown_min):
            continue
        known_days = (t - h0).total_seconds() / 86400
        if known_days < min_history_days:
            continue
        base = baseline_rate(history, ps[j].created_utc, days=max(1, min(7, int(known_days))))
        if i - j + 1 >= max(MIN_POSTS, MIN_BASELINE_RATIO * base):
            c = Cluster(ticker, ps[j:i + 1], baseline_per_hour=base, rule="multi", trigger=t)
            out.append(c)
            last = t
    return out


def cluster_features(c: Cluster) -> dict:
    ps = c.known_at_signal() or c.posts  # only what was visible when the signal fired
    sents = [sentiment(p.text) for p in ps]
    cats = {k: 0 for k in CATALYSTS}
    for p in ps:
        for k, v in catalysts(p.text).items():
            cats[k] = max(cats[k], v)
    all_comments = [ct for p in ps for ct in p.comment_texts]
    agree, sampled = comment_agreement(sum(sents) / len(sents), all_comments) if all_comments else (0.0, 0)
    st = to_utc(c.signal_time).astimezone(ET)
    n_win = posts_in_first_window(Cluster(c.ticker, ps))
    return {
        "ticker": c.ticker,
        "signal_utc": iso(c.signal_time),
        "first_post_utc": iso(c.first),
        "last_post_utc": iso(max(p.created_utc for p in ps)),
        "n_posts": len(ps),
        "n_sources": len({p.source.split("/")[0] for p in ps}),
        "n_subreddits": len({p.source for p in ps if p.source.startswith("reddit/")}),
        "sources": "|".join(sorted({p.source for p in ps})),
        "score_max": max(p.score for p in ps),
        "score_sum": sum(p.score for p in ps),
        "comments_max": max(p.num_comments for p in ps),
        "comments_sum": sum(p.num_comments for p in ps),
        "sentiment_mean": round(sum(sents) / len(sents), 4),
        "sentiment_pos_share": round(sum(s > 0 for s in sents) / len(sents), 4),
        "sentiment_neg_share": round(sum(s < 0 for s in sents) / len(sents), 4),
        "comment_agreement": round(agree, 4),
        "comments_sampled": sampled,
        "baseline_per_hour": round(c.baseline_per_hour, 5),
        "baseline_ratio": round(n_win / max(c.baseline_per_hour, 1e-9), 3),
        **cats,
        "has_primary_source": int(any(is_primary_source(p.url) or p.source.startswith("sec/") for p in ps)),
        "et_hour": st.hour,
        "et_weekday": st.weekday(),
        "in_market_hours": int(is_market_open(c.signal_time)),
        "rule": c.rule,
        "titles": " || ".join(p.title.replace("\n", " ")[:200] for p in ps[:6]),
        "links": " || ".join(p.url for p in ps[:6]),
        "post_ids": "|".join(p.id for p in ps),
    }


# Features the model sees. Ticker identity and raw links are left out on
# purpose so the model learns patterns rather than memorising names.
MODEL_FEATURES = [
    "n_posts", "n_sources", "n_subreddits", "score_max", "score_sum", "comments_max",
    "comments_sum", "sentiment_mean", "sentiment_pos_share", "sentiment_neg_share",
    "comment_agreement", "comments_sampled", "baseline_ratio",
    *CATALYSTS.keys(), "has_primary_source", "et_hour", "in_market_hours",
]
LOG_FEATURES = {"score_max", "score_sum", "comments_max", "comments_sum", "baseline_ratio", "comments_sampled"}


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df.reindex(columns=MODEL_FEATURES).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    for c in LOG_FEATURES:
        X[c] = (X[c].clip(lower=0) + 1).map(math.log)
    return X


# --------------------------------------------------------------------------
# Prices and outcomes (labels only - never used to trigger anything)
# --------------------------------------------------------------------------
def _yf_history(ticker: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(ticker).history(start=start, end=end, interval=interval, auto_adjust=False, prepost=False)
    if df is None or df.empty:
        return pd.DataFrame()
    idx = df.index
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return df[["Open", "High", "Low", "Close"]].dropna()


def pick_resolution(entry: datetime, now: datetime | None = None) -> str:
    """Yahoo keeps 1-minute bars ~30 days and hourly bars ~730 days."""
    age = (to_utc(now or utc_now()) - to_utc(entry)).days
    if age <= 28:
        return "1m"
    if age <= 720:
        return "1h"
    return "1d"


def get_bars(ticker: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
    if interval == "1m":  # Yahoo serves at most 7 days of 1m bars per request
        parts, s = [], to_utc(start)
        while s < to_utc(end):
            e = min(s + timedelta(days=6), to_utc(end))
            parts.append(_yf_history(ticker, s, e, "1m"))
            s = e
        parts = [p for p in parts if not p.empty]
        return pd.concat(parts).sort_index() if parts else pd.DataFrame()
    return _yf_history(ticker, start, end, interval)


def compute_outcome(ticker: str, signal_utc: datetime, now: datetime | None = None, bars_fn=get_bars,
                    resolution: str | None = None) -> dict:
    """Entry = first regular-hours price at/after the signal. Returns at +60
    minutes of trading, at that session's close and at the next session's
    close. Status is 'ok', 'pending' (not enough time passed) or 'no_price'.
    A missing price is never turned into a 0% return."""
    now = to_utc(now or utc_now())
    entry_t, close_t = next_session_open(signal_utc)
    nxt_open, nxt_close = following_session(close_t)
    out = {"ticker": ticker, "entry_utc": iso(entry_t), "status": "pending", "computed_utc": iso(now)}
    if now < nxt_close + timedelta(minutes=30):
        return out
    res = resolution or pick_resolution(entry_t, now)
    out["price_resolution"] = res
    if res == "1d":
        bars = bars_fn(ticker, entry_t - timedelta(days=5), nxt_close + timedelta(days=2), "1d")
        if bars.empty:
            out["status"] = "no_price"
            return out
        day = bars.index.tz_convert(ET).date
        d0 = bars[day == entry_t.astimezone(ET).date()]
        d1 = bars[day == nxt_open.astimezone(ET).date()]
        if d0.empty or d1.empty:
            out["status"] = "no_price"
            return out
        at_open = entry_t == market_session_at(entry_t)[0] if market_session_at(entry_t) else True
        p0 = float(d0["Open"].iloc[0]) if at_open else float(d0["Close"].iloc[0])
        out.update(entry_price=round(p0, 4), ret_60m="",
                   ret_eod=round((float(d0["Close"].iloc[0]) / p0 - 1) * 100, 3),
                   ret_1d=round((float(d1["Close"].iloc[0]) / p0 - 1) * 100, 3),
                   max_up_1d=round((max(float(d0["High"].iloc[0]), float(d1["High"].iloc[0])) / p0 - 1) * 100, 3),
                   max_down_1d=round((min(float(d0["Low"].iloc[0]), float(d1["Low"].iloc[0])) / p0 - 1) * 100, 3),
                   status="ok")
        return out
    bars = bars_fn(ticker, entry_t - timedelta(hours=2), nxt_close + timedelta(hours=1), res)
    if bars.empty:
        out["status"] = "no_price"
        return out
    step = {"1m": timedelta(minutes=1), "5m": timedelta(minutes=5)}.get(res, timedelta(hours=1))
    # bar labelled t covers [t, t+step): the first bar whose span contains the entry
    after = bars[bars.index + step > pd.Timestamp(entry_t)]
    if after.empty:
        out["status"] = "no_price"
        return out
    b0 = after.iloc[0]
    p0 = float(b0["Open"]) if after.index[0] >= pd.Timestamp(entry_t) - timedelta(seconds=1) else float(b0["Close"])

    def close_at(t: datetime):
        sub = bars[bars.index + step <= pd.Timestamp(t) + timedelta(seconds=1)]
        return float(sub["Close"].iloc[-1]) if not sub.empty else None

    t60 = min(entry_t + timedelta(minutes=60), close_t)
    p60, peod, p1d = close_at(t60), close_at(close_t), close_at(nxt_close)
    window = bars[(bars.index >= pd.Timestamp(entry_t) - step) & (bars.index < pd.Timestamp(nxt_close))]
    if None in (peod, p1d) or window.empty or p0 <= 0:
        out["status"] = "no_price"
        return out
    out.update(entry_price=round(p0, 4),
               ret_60m=round((p60 / p0 - 1) * 100, 3) if p60 else "",
               ret_eod=round((peod / p0 - 1) * 100, 3),
               ret_1d=round((p1d / p0 - 1) * 100, 3),
               max_up_1d=round((float(window["High"].max()) / p0 - 1) * 100, 3),
               max_down_1d=round((float(window["Low"].min()) / p0 - 1) * 100, 3),
               status="ok")
    return out


# --------------------------------------------------------------------------
# Alpaca (free paper account): news history and minute bars for any date
# --------------------------------------------------------------------------
ALPACA_DATA = "https://data.alpaca.markets"


def alpaca_headers() -> dict | None:
    k, s = os.getenv("ALPACA_API_KEY", "").strip(), os.getenv("ALPACA_SECRET_KEY", "").strip()
    return {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s, **HTTP_HEADERS} if k and s else None


def alpaca_bars_multi(symbols: list[str], start: datetime, end: datetime, timeframe: str = "5Min",
                      chunk: int = 100) -> dict[str, pd.DataFrame]:
    """Regular-hours bars for many symbols at once (SIP feed, falls back to IEX).
    Returns {ticker: DataFrame with a UTC index}; tickers without bars are left out."""
    h = alpaca_headers()
    if not h or not symbols:
        return {}
    raw: dict[str, list] = {}
    for i in range(0, len(symbols), chunk):
        part, token = sorted(set(symbols[i:i + chunk])), None
        while True:
            feed = os.getenv("ALPACA_FEED", "sip")
            params = {"symbols": ",".join(part), "timeframe": timeframe, "start": iso(start), "end": iso(end),
                      "limit": 10000, "adjustment": "split", "feed": feed}
            if token:
                params["page_token"] = token
            try:
                js = http_get(f"{ALPACA_DATA}/v2/stocks/bars", params=params, headers=h, tries=4).json()
            except RuntimeError as e:
                if feed == "sip" and ("403" in str(e) or "subscription" in str(e).lower()):
                    os.environ["ALPACA_FEED"] = "iex"
                    token = None
                    continue
                raise
            for t, rows in (js.get("bars") or {}).items():
                raw.setdefault(t, []).extend(rows)
            token = js.get("next_page_token")
            if not token:
                break
    out = {}
    for t, rows in raw.items():
        df = pd.DataFrame(rows)
        df.index = pd.to_datetime(df["t"], utc=True)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df = df[~df.index.duplicated(keep="last")].sort_index()
        et = df.index.tz_convert(ET)
        mins = et.hour * 60 + et.minute
        out[t] = df if timeframe.endswith(("Day", "Week", "Month")) else df[(mins >= 570) & (mins < 960)]
    return out


def alpaca_bars(ticker: str, start: datetime, end: datetime, timeframe: str = "5Min") -> pd.DataFrame:
    """Regular-hours bars for one ticker from Alpaca (SIP feed, falls back to IEX). UTC index."""
    return alpaca_bars_multi([ticker], start, end, timeframe).get(ticker, pd.DataFrame())


def alpaca_news(start: datetime, end: datetime, symbols: str | None = None) -> list[dict]:
    h = alpaca_headers()
    if not h:
        return []
    out, token = [], None
    while True:
        params = {"start": iso(start), "end": iso(end), "limit": 50, "sort": "asc", "include_content": "false"}
        if symbols:
            params["symbols"] = symbols
        if token:
            params["page_token"] = token
        js = http_get(f"{ALPACA_DATA}/v1beta1/news", params=params, headers=h, tries=5).json()
        out += js.get("news", [])
        token = js.get("next_page_token")
        if not token:
            return out
        time.sleep(0.32)  # free plan: 200 requests/minute


def label_from_return(ret) -> str:
    try:
        r = float(ret)
    except (TypeError, ValueError):
        return ""
    if r >= MOVE_THRESHOLD_PCT:
        return "up"
    if r <= -MOVE_THRESHOLD_PCT:
        return "down"
    return "flat"


# --------------------------------------------------------------------------
# CSV helpers (append-only, de-duplicated by id)
# --------------------------------------------------------------------------
def read_csv(path: str, fields: list[str]) -> pd.DataFrame:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=fields)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def append_rows(path: str, fields: list[str], rows: list[dict], key: str | None = None) -> int:
    """Append rows, skipping any whose `key` already exists. Returns rows written."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    existing: set[str] = set()
    if key and os.path.exists(path):
        existing = set(read_csv(path, fields).get(key, pd.Series(dtype=str)))
    new = [r for r in rows if not key or str(r.get(key)) not in existing]
    if key:
        uniq = {}
        for r in new:
            uniq.setdefault(str(r.get(key)), r)
        new = list(uniq.values())
    if not new:
        return 0
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerows(new)
    return len(new)


def upsert_outcomes(rows: list[dict]) -> None:
    df = read_csv(OUTCOMES_CSV, OUTCOME_FIELDS)
    new = pd.DataFrame(rows).reindex(columns=OUTCOME_FIELDS).fillna("")
    df = pd.concat([df, new]).drop_duplicates("signal_id", keep="last")
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(OUTCOMES_CSV, index=False)


def load_state() -> dict:
    try:
        with open(STATE_JSON, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(STATE_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, sort_keys=True)


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
_session = requests.Session()


def http_get(url: str, params: dict | None = None, headers: dict | None = None, tries: int = 5, timeout: int = 30):
    """GET with retries and backoff on 429/5xx. Raises on final failure."""
    last = None
    for i in range(tries):
        try:
            r = _session.get(url, params=params, headers=headers or HTTP_HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            # Arctic Shift answers 422 "Timeout. Maybe slow down a bit" when busy
            if r.status_code not in (422, 429, 500, 502, 503, 504):
                break
        except requests.RequestException as e:
            last = str(e)
        time.sleep(5 * 2 ** i)
    raise RuntimeError(f"GET {url} failed: {last}")


# --------------------------------------------------------------------------
# Model scoring
# --------------------------------------------------------------------------
def load_model():
    """Returns (model_dict, metrics) or (None, metrics_or_empty)."""
    metrics = {}
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON, encoding="utf-8") as f:
            metrics = json.load(f)
    if not os.path.exists(MODEL_PKL) or not metrics.get("trusted"):
        return None, metrics
    import joblib

    return joblib.load(MODEL_PKL), metrics


def score(model: dict, feats: dict) -> float:
    """Probability that this signal is followed by a big move (either way)."""
    X = feature_matrix(pd.DataFrame([feats]))
    clf = model["clf"]
    proba = clf.predict_proba(X.values)[0]
    classes = list(clf.classes_)
    return float(1.0 - proba[classes.index("flat")]) if "flat" in classes else float(proba.max())
