#!/usr/bin/env python3
"""
scanner.py - live EarlyNewsChecker.

Layers
  1. Chatter and breaking events (decide WHAT and WHICH WAY):
       Stocktwits trending + symbol streams, SEC 8-K filings, press-release
       wires (PR Newswire, GlobeNewswire, Business Wire), Bluesky (cashtags, or
       a company name next to a crisis word), Wikipedia edit bursts on company
       pages, and Reddit when REDDIT_CLIENT_ID/SECRET are set (Reddit blocks
       GitHub's servers without a key).
  2. Clustering with engine.py: 2+ posts within 60 min that are 3x a ticker's
     normal rate, or one high-engagement post whose comments agree.
  3. Price-confirmed timing (timing.py, adapted from NewsWave): volume surge,
     impulse in the chatter's direction, 9-EMA pullback, breakout -> entry.

Discord messages (regular hours only, NYSE calendar):
  WATCH  - unusual chatter found: direction, catalyst, links. Not an entry yet.
  ENTRY  - price confirmed: entry trigger, stop, exit plan, measured track record.

Every qualifying cluster is logged to dataset/signals.csv so outcomes can be
measured and the model can learn, whether or not it was alerted.

Usage
  python scanner.py --once [--dry-run]      one polling cycle (no streams)
  python scanner.py --loop [--dry-run]      run from pre-market until the close
  python scanner.py --test-alert            one clearly marked test message
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime

import pandas as pd

import engine as E
import timing as T

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("scanner")

WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
SEC_UA = os.getenv("SEC_USER_AGENT", "EarlyNewsChecker research admin@example.invalid")
REDDIT_ID = os.getenv("REDDIT_CLIENT_ID", "").strip()
REDDIT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
SUBREDDITS = os.getenv("SUBREDDITS", "wallstreetbets,stocks,StockMarket,pennystocks,options,news,aviation").split(",")
RSS_FEEDS = {
    "rss/prnewswire": "https://www.prnewswire.com/rss/news-releases-list.rss",
    "rss/businesswire": "https://feed.businesswire.com/rss/home/?rss=G1QFDERJXkJeEFtRWA==",
}
SEC_FEED = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&count=100&output=atom"
POLL_SECONDS = int(E.env_float("POLL_SECONDS", 120))
ALERT_COOLDOWN_MIN = int(E.env_float("ALERT_COOLDOWN_MIN", 180))
WATCH_MINUTES = int(E.env_float("WATCH_MINUTES", 60))
STOCKTWITS_STREAMS_PER_CYCLE = int(E.env_float("STOCKTWITS_STREAMS_PER_CYCLE", 8))
SEND_WATCH = os.getenv("SEND_WATCH", "0") == "1"   # WATCH messages are off: only ENTRY is actionable
MAX_WATCH_MSGS_PER_HOUR = int(E.env_float("MAX_WATCH_MSGS_PER_HOUR", 3))
STRONG_RATIO = E.env_float("STRONG_RATIO", 5.0)   # used while the model is not trusted
MAX_WATCHING = int(E.env_float("MAX_WATCHING", 600))   # prices come in bulk, so many watches are cheap
MAX_ENTRIES_PER_DAY = int(E.env_float("MAX_ENTRIES_PER_DAY", 5))
# Paper sizing: Chase's $1,000 plan ($50-$250 positions, $50 daily loss limit) scaled 100x to the
# $100,000 paper account so shorts work too (a real $1,000 account couldn't short: Alpaca needs $2,000+).
ACCOUNT_USD = E.env_float("ACCOUNT_USD", 100000)
MIN_POSITION_USD = E.env_float("MIN_POSITION_USD", 5000)     # weakest setups
MAX_POSITION_USD = E.env_float("MAX_POSITION_USD", 25000)    # strongest hype spikes
STALE_ENTRY_MINUTES = E.env_float("STALE_ENTRY_MINUTES", 10)  # skip setups that triggered longer ago than this
DAILY_LOSS_LIMIT_USD = E.env_float("DAILY_LOSS_LIMIT_USD", 5000)  # closed losses + open risk; no new entries past it
ALLOW_SHORT = os.getenv("ALLOW_SHORT", "1") == "1"
NEWS_CARRY_HOURS = 18
# Alpaca PAPER trading (fake money). The URL is fixed to the paper endpoint on purpose.
PAPER_API = "https://paper-api.alpaca.markets/v2"
PAPER_TRADING = os.getenv("PAPER_TRADING", "1") == "1"
PAPER_TRADES_CSV = os.path.join(E.DATA_DIR, "paper_trades.csv")
PAPER_FIELDS = ["signal_id", "ticker", "side", "qty", "opened_utc", "planned_entry", "entry_fill", "stop",
                "closed_utc", "exit_fill", "exit_reason", "r", "pnl_usd"]   # overnight news is watched from the next open if it is this recent
HISTORY_DAYS = 7
UA = E.HTTP_HEADERS


# =========================================================== company names
_SUFFIX = re.compile(r"\b(the|inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|sa|nv|ag|se|class [a-c])\b\.?", re.I)


def norm_name(s: str) -> str:
    s = re.sub(r"/[a-z]{2,3}/", " ", s.lower())
    s = _SUFFIX.sub(" ", s.replace(",", " ").replace(".", " ").replace("&", " and "))
    return re.sub(r"\s+", " ", s).strip()


def company_names() -> dict[str, str]:
    """normalized company name -> ticker, from SEC's public list (cached weekly)."""
    path = os.path.join(E.DATA_DIR, "sec_names.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 7 * 86400:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    try:
        data = E.http_get(E.SEC_TICKERS, headers={"User-Agent": SEC_UA}).json()
        m: dict[str, str] = {}
        for v in data.values():  # first listed = primary share class
            n = norm_name(v["title"])
            if len(n) >= 4:
                m.setdefault(n, v["ticker"].upper())
        os.makedirs(E.DATA_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(m, f)
        return m
    except Exception as e:
        log.warning("SEC name list: %s", e)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return {}


# =========================================================== polled sources
def stocktwits_trending() -> list[str]:
    r = E.http_get("https://api.stocktwits.com/api/2/trending/symbols.json", tries=2)
    return [s["symbol"].upper() for s in r.json().get("symbols", []) if s.get("symbol")]


def stocktwits_stream(sym: str, now: datetime | None = None) -> tuple[list[E.Post], float]:
    """Newest 30 messages, plus the symbol's normal messages/hour estimated
    from the part of the page older than one hour."""
    r = E.http_get(f"https://api.stocktwits.com/api/2/streams/symbol/{sym}.json", tries=2)
    posts = []
    for m in r.json().get("messages", []):
        sent = ((m.get("entities") or {}).get("sentiment") or {}).get("basic") or ""
        body = (m.get("body") or "") + (f" {sent.lower()}" if sent else "")
        posts.append(E.Post(id=f"st_{m.get('id')}", source="stocktwits", created_utc=E.to_utc(m.get("created_at")),
                            title=(m.get("body") or "")[:140], body=body,
                            url=f"https://stocktwits.com/message/{m.get('id')}",
                            score=int((m.get("likes") or {}).get("total") or 0), tickers=[sym]))
    return posts, stocktwits_rate(posts, now)


def stocktwits_rate(posts: list[E.Post], now: datetime | None = None) -> float:
    now = E.to_utc(now or E.utc_now())
    old = [p.created_utc for p in posts if p.created_utc < now - timedelta(hours=1)]
    if len(old) < 3:
        return 0.0
    span_h = max((now - timedelta(hours=1) - min(old)).total_seconds() / 3600, 0.25)
    return len(old) / span_h


_ITEM = re.compile(r"<(item|entry)\b.*?</\1>", re.S | re.I)


def _tag(chunk: str, name: str) -> str:
    m = re.search(rf"<{name}\b[^>]*>(.*?)</{name}>", chunk, re.S | re.I)
    if not m:
        m2 = re.search(rf"<{name}\b[^>]*href=\"([^\"]+)\"", chunk, re.I)
        return m2.group(1) if m2 else ""
    s = re.sub(r"^<!\[CDATA\[|\]\]>$", "", m.group(1).strip())
    return html.unescape(re.sub(r"<[^>]+>", " ", s)).strip()


def _when(s: str):
    if not s:
        return None
    try:
        return E.to_utc(parsedate_to_datetime(s))
    except (TypeError, ValueError):
        try:
            return E.to_utc(s)
        except Exception:
            return None


def parse_feed(txt: str, source: str) -> list[E.Post]:
    out = []
    for ch in (m.group(0) for m in _ITEM.finditer(txt)):
        title, link = _tag(ch, "title"), _tag(ch, "link")
        when = _when(_tag(ch, "pubDate") or _tag(ch, "updated") or _tag(ch, "published"))
        if title and when is not None:  # undated items cannot be placed in time
            out.append(E.Post(id=f"{source}:{link or title}", source=source, created_utc=when, title=title,
                              body=_tag(ch, "description") or _tag(ch, "summary"), url=link))
    return out


SEC_NAME_RE = re.compile(r"^8-K\S*\s*-\s*(.+?)\s*\(\d+\)")
SEC_ITEMS = {
    "1.01": "agreement contract", "1.03": "bankruptcy", "2.01": "acquisition", "2.02": "earnings results",
    "2.05": "layoffs", "2.06": "impairment", "3.01": "delisting", "4.02": "restatement",
    "5.02": "ceo cfo departure appointed", "7.01": "announces", "8.01": "announces",
}


def sec_posts(txt: str, names: dict[str, str]) -> list[E.Post]:
    posts = parse_feed(txt, "sec/8-K")
    for p in posts:
        m = SEC_NAME_RE.match(p.title)
        t = names.get(norm_name(m.group(1))) if m else None
        p.tickers = [t] if t else []
        items = re.findall(r"Item (\d\.\d\d)", p.body)
        p.body += " " + " ".join(SEC_ITEMS.get(i, "") for i in items)
    return posts


_reddit_token = {"value": None, "exp": 0.0}


def reddit_new(sub: str) -> list[E.Post]:
    import requests
    if time.time() > _reddit_token["exp"]:
        r = requests.post("https://www.reddit.com/api/v1/access_token", auth=(REDDIT_ID, REDDIT_SECRET),
                          data={"grant_type": "client_credentials"}, headers=UA, timeout=20)
        r.raise_for_status()
        _reddit_token.update(value=r.json()["access_token"], exp=time.time() + r.json().get("expires_in", 3600) - 60)
    r = E.http_get(f"https://oauth.reddit.com/r/{sub}/new", params={"limit": 100, "raw_json": 1},
                   headers={**UA, "Authorization": f"bearer {_reddit_token['value']}"}, tries=2)
    out = []
    for ch in r.json().get("data", {}).get("children", []):
        d = ch["data"]
        out.append(E.Post(id=f"t3_{d['id']}", source=f"reddit/{sub}", created_utc=E.to_utc(d["created_utc"]),
                          title=d.get("title") or "", body=d.get("selftext") or "",
                          url="https://www.reddit.com" + d.get("permalink", ""),
                          score=int(d.get("score") or 0), num_comments=int(d.get("num_comments") or 0)))
    return out


# =========================================================== streamed sources
CASHTAG = re.compile(r"\$([A-Z]{1,5})\b")
CRISIS_WORDS = re.compile(
    r"\b(crash(ed|es)?|explosion|exploded|fire|killed|shot|dies|died|dead|arrested|resigns?|fired|ousted|"
    r"emergency landing|grounded|recall(ed|s)?|outage|hacked|breach|bankrupt\w*|fraud|raid(ed)?|indicted|"
    r"evacuat\w+|derail\w*|collapse[ds]?|lawsuit|investigation|strike)\b", re.I)


class StreamCollector:
    """Background listeners for Bluesky (Jetstream) and Wikipedia edits."""

    def __init__(self, names: dict[str, str], valid: set[str]):
        self.q: queue.Queue = queue.Queue()
        self.valid = valid
        self.names = names
        self.stop = threading.Event()
        # free text: multi-word company names + the curated single-word list
        phrases = {n: t for n, t in names.items() if " " in n and len(n) >= 8}
        phrases.update(E.NAME_TO_TICKER)
        self.phrases = phrases
        keys = sorted(phrases, key=len, reverse=True)
        self.phrase_re = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b") if keys else None
        self.wiki_editors: dict[str, dict[str, datetime]] = {}
        self.stats = {"bluesky_events": 0, "bluesky_kept": 0, "wiki_events": 0, "wiki_kept": 0}

    def start(self):
        threading.Thread(target=self._run_bluesky, daemon=True).start()
        threading.Thread(target=self._run_wiki, daemon=True).start()

    def drain(self) -> list[E.Post]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def match(self, text: str) -> list[str]:
        tick = [t for t in CASHTAG.findall(text) if t in self.valid]
        if not tick and self.phrase_re and CRISIS_WORDS.search(text):
            tick = [self.phrases[m] for m in self.phrase_re.findall(text.lower()) if m in self.phrases]
        return [t for t in dict.fromkeys(tick) if t in self.valid][:3]

    def bluesky_event(self, m: dict) -> E.Post | None:
        self.stats["bluesky_events"] += 1
        c = m.get("commit") or {}
        if c.get("operation") != "create":
            return None
        rec = c.get("record") or {}
        text = rec.get("text") or ""
        langs = rec.get("langs") or ["en"]
        if not text or "en" not in langs:
            return None
        tick = self.match(text)
        if not tick:
            return None
        self.stats["bluesky_kept"] += 1
        did, rkey = m.get("did", ""), c.get("rkey", "")
        return E.Post(id=f"bsky:{did}/{rkey}", source="bluesky",
                      created_utc=E.to_utc(m.get("time_us", time.time() * 1e6) / 1e6),
                      title=text[:200], body=text, url=f"https://bsky.app/profile/{did}/post/{rkey}", tickers=tick)

    def wiki_event(self, d: dict) -> E.Post | None:
        self.stats["wiki_events"] += 1
        if d.get("wiki") != "enwiki" or d.get("namespace") != 0 or d.get("bot"):
            return None
        title = d.get("title", "")
        t = self.names.get(norm_name(title))
        if not t or t not in self.valid:
            return None
        user = d.get("user", "")
        when = E.to_utc(d.get("timestamp", time.time()))
        eds = self.wiki_editors.setdefault(t, {})
        if user in eds and eds[user] > when - timedelta(hours=2):
            return None  # one "post" per distinct editor per 2 hours
        eds[user] = when
        self.stats["wiki_kept"] += 1
        return E.Post(id=f"wiki:{title}:{user}:{int(when.timestamp()) // 7200}", source="wikipedia", created_utc=when,
                      title=f"Wikipedia edit: {title} - {(d.get('comment') or '')[:120]}", body=d.get("comment") or "",
                      url=f"https://en.wikipedia.org/w/index.php?title={title.replace(' ', '_')}&action=history",
                      tickers=[t])

    def _run_bluesky(self):
        import asyncio
        import websockets

        url = "wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post"

        async def main():
            while not self.stop.is_set():
                try:
                    async with websockets.connect(url, max_size=2 ** 22, ping_interval=30) as ws:
                        while not self.stop.is_set():
                            p = self.bluesky_event(json.loads(await ws.recv()))
                            if p:
                                self.q.put(p)
                except Exception as e:
                    log.warning("bluesky stream: %s (reconnecting)", e)
                    await asyncio.sleep(10)

        asyncio.run(main())

    def _run_wiki(self):
        import requests

        while not self.stop.is_set():
            try:
                r = requests.get("https://stream.wikimedia.org/v2/stream/recentchange", stream=True, headers=UA, timeout=60)
                for line in r.iter_lines():
                    if self.stop.is_set():
                        return
                    if line.startswith(b"data:"):
                        p = self.wiki_event(json.loads(line[5:]))
                        if p:
                            self.q.put(p)
            except Exception as e:
                log.warning("wikipedia stream: %s (reconnecting)", e)
                time.sleep(10)


# =========================================================== prices (timing only)
class BulkBars:
    """5-minute Alpaca bars for every watched ticker, fetched in bulk: about 12
    days of history once per ticker per day (for the volume baseline), then
    today's bars for all watched tickers in one batch per cycle. Live data on the
    free plan is IEX only, so the whole series uses IEX for consistent volume."""

    def __init__(self):
        os.environ.setdefault("ALPACA_FEED", "iex")
        self.day = None
        self.hist: dict[str, pd.DataFrame] = {}
        self.today: dict[str, pd.DataFrame] = {}

    def prefetch(self, tickers: list[str], now: datetime) -> None:
        sess = E.market_session_at(now)
        if not sess or not tickers:
            return
        if self.day != sess[0]:
            self.day, self.hist, self.today = sess[0], {}, {}
        need = [t for t in tickers if t not in self.hist]
        if need:
            got = E.alpaca_bars_multi(need, sess[0] - timedelta(days=12), sess[0])
            for t in need:
                self.hist[t] = got.get(t, pd.DataFrame())
        got = E.alpaca_bars_multi(sorted(set(tickers)), sess[0], now)
        for t in tickers:
            self.today[t] = got.get(t, self.today.get(t, pd.DataFrame()))

    def __call__(self, t: str) -> pd.DataFrame:
        parts = [x for x in (self.hist.get(t), self.today.get(t)) if x is not None and not x.empty]
        return pd.concat(parts).sort_index() if parts else pd.DataFrame()


def bars_5m(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(ticker).history(period="7d", interval="5m", prepost=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df.index = df.index.tz_convert("UTC")
    return df[["Open", "High", "Low", "Close", "Volume"]]


# =========================================================== discord
def direction(f: dict) -> str:
    s = float(f["sentiment_mean"])
    return "Bullish" if s > 0.15 else "Bearish" if s < -0.15 else "Mixed"


def track_record(metrics: dict) -> str:
    """Replay of this exact rule (news -> price confirmation, first entries of the day)."""
    full = metrics.get("entry_backtest_all_signals") or {}
    bt = full.get("first_per_day") or full
    n = int(bt.get("trades") or 0)
    if not n:
        return "not measured yet, treat as unproven."
    slip = full.get("slippage_pct_each_way")
    txt = (f"{n} past entries: {bt['win_rate']:.0%} winners, average {bt['avg_r']:+.2f}R"
           + (f" after {slip:g}% slippage each way" if slip else "") + f" ({full.get('period', '')}).")
    txt += " Short history, treat as unproven." if full.get("trading_days", 0) < 60 else ""
    live = metrics.get("live") or {}
    if live.get("paper_trades"):
        txt += (f" Live paper so far: {live['paper_trades']} trades, {live['win_rate']:.0%} winners, "
                f"average {live['avg_r']:+.2f}R.")
    return txt


def watch_embed(f: dict, metrics: dict) -> dict:
    cats = [k[4:].replace("_", " ") for k in E.CATALYSTS if int(f.get(k, 0))]
    d = direction(f)
    lines = [
        f"**Direction:** {d} (sentiment {float(f['sentiment_mean']):+.2f})",
        f"**Catalyst:** {', '.join(cats) if cats else 'none detected'}",
        f"**Activity:** {f['n_posts']} posts from {f['sources'].replace('|', ', ')}, "
        f"{float(f['baseline_ratio']):.0f}x this ticker's normal rate",
        f"**Next:** watching price for up to {WATCH_MINUTES} min. An ENTRY message follows only if price confirms.",
    ]
    hr = (metrics.get("what_the_data_says") or {}).get("overall_big_move_rate")
    if hr is not None:
        lines.append(f"**History:** {hr:.0%} of past signals moved {E.MOVE_THRESHOLD_PCT:g}%+ by the close.")
    lines.append("")
    lines += [f"[{t[:90]}]({u})" for t, u in zip(f["titles"].split(" || ")[:5], f["links"].split(" || ")[:5]) if u]
    return {"title": f"WATCH {f['ticker']}: unusual {d.lower()} chatter", "description": "\n".join(lines)[:3900],
            "color": 0xFFBF00, "timestamp": f["signal_utc"],
            "footer": {"text": "EarlyNewsChecker | research signal, not financial advice"}}


def entry_embed(f: dict, s: T.Setup, side: int, metrics: dict) -> dict:
    risk = abs(s.entry_price - s.stop)
    lines = [
        (f"**{'Long' if side > 0 else 'Short'} setup confirmed** by price after news: "
         f"[{f['headline'][:150]}]({f.get('link') or ''})" if f.get("headline") else
         f"**{'Long' if side > 0 else 'Short'} setup confirmed** by price after {f['n_posts']} posts of chatter."),
        f"**Entry trigger:** {s.entry_price:.2f} (broke {'above' if side > 0 else 'below'} the pullback after the first push)",
        f"**Stop:** {s.stop:.2f} ({risk / s.entry_price:.1%} away)",
        f"**Exit plan:** out after 60 min unless at least {(s.entry_price + side * 0.5 * risk):.2f} (+0.5R); otherwise by the close.",
        f"**Why:** volume {s.rvol:.1f}x normal and a {s.impulse_pct:.1f}% move.",
        (f"**Hype:** {f['mentions_60m']} mentions in the last hour" +
         (f", {float(f['spike']):.0f}x normal; " if f["mentions_60m"] >= HYPE_MIN_MENTIONS else " (no spike); ") +
         f"first seen on {f['first_source'] or 'n/a'}" + (f" {f['lead_min']} min before entry." if f.get('lead_min') != '' else ".")
         if "spike" in f else "**Hype:** not measured."),
        "**Size:** risk a fixed small amount per trade; most entries lose 1R and a few winners pay for them.",
        f"**Track record:** {track_record(metrics)}",
    ]
    return {"title": f"ENTRY {f['ticker']} {'LONG' if side > 0 else 'SHORT'} @ {s.entry_price:.2f}",
            "description": "\n".join(lines)[:3900], "color": 0x19A974 if side > 0 else 0xE7040F,
            "timestamp": E.iso(s.entry_time),
            "footer": {"text": "EarlyNewsChecker | research signal, not financial advice"}}


def send(payload: dict, dry_run: bool) -> bool:
    title = (payload.get("embeds") or [{}])[0].get("title") or payload.get("content")
    if dry_run:
        log.info("[dry-run] %s", title)
        return True
    if not WEBHOOK:
        log.error("DISCORD_WEBHOOK_URL not set; not sent: %s", title)
        return False
    import requests
    r = requests.post(WEBHOOK, json=payload, timeout=20)
    if r.status_code >= 300:
        log.error("Discord HTTP %s: %s", r.status_code, r.text[:300])
        return False
    return True


# =========================================================== scanner
LIVE_ENTRIES_CSV = os.path.join(E.DATA_DIR, "live_entries.csv")
LIVE_ENTRY_FIELDS = ["signal_id", "ticker", "side", "entry_utc", "entry", "stop", "rvol", "impulse_pct", "watch_since",
                     "spike", "mentions_60m", "normal_per_hour", "sources_24h", "first_source", "lead_min",
                     "priority", "confidence", "sent", "paper", "skipped", "headline"]
HYPE_MIN_MENTIONS = 3   # fewer mentions in an hour is not a spike, whatever the ratio
_FAMILY_PREFIX = (("st_", "stocktwits"), ("t3_", "reddit"), ("bsky:", "bluesky"), ("wiki:", "wikipedia"),
                  ("news_", "news"))


def family_of_id(pid: str) -> str:
    for pre, fam in _FAMILY_PREFIX:
        if pid.startswith(pre):
            return fam
    return pid.split(":", 1)[0].split("/", 1)[0] or "other"


def hype(state: dict, t: str, now: datetime) -> dict:
    """Hype as a spike: mentions in the last 60 min vs this ticker's normal hourly
    rate over the past week (all sources), plus which source mentioned it first."""
    m = state.get("mentions", {}).get(t, {})
    seen = sorted((E.to_utc(v), k) for k, v in m.items())
    hist = [x for x, _ in seen]
    n60 = sum(1 for x in hist if now - timedelta(minutes=60) < x <= now)
    base = E.baseline_rate(hist, now)
    first: dict[str, datetime] = {}
    for x, k in seen:
        if now - timedelta(hours=24) <= x <= now:
            first.setdefault(family_of_id(k), x)
    lead = min(first.items(), key=lambda i: i[1]) if first else None
    return {"spike": round(n60 / base, 1), "mentions_60m": n60, "normal_per_hour": round(base, 3),
            "sources_24h": "|".join(sorted(first)), "first_source": lead[0] if lead else "",
            "lead_min": round((now - lead[1]).total_seconds() / 60) if lead else ""}


def source_weight(metrics: dict, fam: str) -> float:
    """Learned in train.py: how much more often signals from this source were
    followed by a big move than average (shrunk toward 1 when data is thin)."""
    try:
        return float((metrics.get("source_weights") or {}).get(fam, 1.0))
    except (TypeError, ValueError):
        return 1.0


def update_history(state: dict, posts: list[E.Post], now: datetime) -> None:
    m = state.setdefault("mentions", {})
    cutoff = now - timedelta(days=HISTORY_DAYS)
    for p in posts:
        for t in p.tickers:
            m.setdefault(t, {})[p.id] = E.iso(p.created_utc)
    for t in list(m):
        m[t] = {k: v for k, v in m[t].items() if E.to_utc(v) >= cutoff}
        if not m[t]:
            del m[t]


class Scanner:
    def __init__(self, dry_run: bool, stream: bool = True, valid: set[str] | None = None,
                 names: dict[str, str] | None = None, bars_fn=None):
        self.dry_run = dry_run
        self.valid = valid if valid is not None else E.refresh_valid_tickers()
        self.names = names if names is not None else company_names()
        self.tnames = E.ticker_names() if valid is None else {}  # for checking news symbols
        self.state = E.load_state()
        self.model, self.metrics = E.load_model()
        self.bars_fn = bars_fn or (BulkBars() if E.alpaca_headers() else bars_5m)
        self.collector = StreamCollector(self.names, self.valid) if stream else None
        if self.collector:
            self.collector.start()
        self.buffer: dict[str, E.Post] = {}
        self.st_rates: dict[str, float] = {}
        self.st_cursor = 0
        self.paper = Paper(self.state, enabled=not dry_run)

    def poll(self) -> list[E.Post]:
        posts: list[E.Post] = []
        try:
            trending = stocktwits_trending()
            self.state["stocktwits_trending"] = trending[:30]
        except Exception as e:
            log.warning("stocktwits trending: %s", e)
            trending = self.state.get("stocktwits_trending", [])
        watch = [s for s in self.state.get("watch", {})]
        rest = [s for s in dict.fromkeys(trending) if s in self.valid and s not in watch]
        n = STOCKTWITS_STREAMS_PER_CYCLE
        pick = watch + [rest[(self.st_cursor + i) % len(rest)] for i in range(min(n, len(rest)))] if rest else watch
        self.st_cursor += n
        for s in dict.fromkeys(pick):
            try:
                ps, rate = stocktwits_stream(s)
                posts += ps
                if rate:
                    self.st_rates[s] = rate
            except Exception as e:
                log.warning("stocktwits %s: %s", s, e)
            time.sleep(0.5)
        for src, url in RSS_FEEDS.items():
            try:
                fp = parse_feed(E.http_get(url, tries=2).text, src)
                for p in fp:
                    p.tickers = E.extract_tickers(p.text, self.valid)[:3]
                posts += fp
            except Exception as e:
                log.warning("%s: %s", src, e)
        try:
            posts += sec_posts(E.http_get(SEC_FEED, headers={"User-Agent": SEC_UA}, tries=2).text, self.names)
        except Exception as e:
            log.warning("sec: %s", e)
        if E.alpaca_headers():
            try:
                # catch up on everything since the last poll (overnight news on the first run)
                now = E.utc_now()
                since = max(E.to_utc(self.state.get("news_polled_utc") or E.iso(now - timedelta(hours=NEWS_CARRY_HOURS))),
                            now - timedelta(hours=NEWS_CARRY_HOURS)) - timedelta(minutes=2)
                for n in E.alpaca_news(since, now):
                    text = f"{n.get('headline') or ''} {n.get('summary') or ''}"
                    syms = [x for x in (n.get("symbols") or []) if x in self.valid and E.news_is_about(x, text, self.tnames)]
                    if syms and len(n.get("symbols") or []) <= 2:
                        posts.append(E.Post(id=f"news_{n['id']}", source=f"news/{(n.get('source') or 'alpaca').lower()}",
                                            created_utc=E.to_utc(n["created_at"]), title=n.get("headline") or "",
                                            body=n.get("summary") or "", url=n.get("url") or "", tickers=syms))
                self.state["news_polled_utc"] = E.iso(now)
            except Exception as e:
                log.warning("alpaca news: %s", e)
        if REDDIT_ID and REDDIT_SECRET:
            for sub in SUBREDDITS:
                try:
                    rp = reddit_new(sub.strip())
                    for p in rp:
                        p.tickers = E.extract_tickers(p.text, self.valid)[:3]
                    posts += rp
                except Exception as e:
                    log.warning("reddit r/%s: %s", sub, e)
        if self.collector:
            posts += self.collector.drain()
        return posts

    def cycle(self, now: datetime | None = None, posts: list[E.Post] | None = None) -> list[dict]:
        now = E.to_utc(now or E.utc_now())
        posts = self.poll() if posts is None else posts
        for p in posts:
            if p.tickers and now - timedelta(hours=24) <= p.created_utc <= now + timedelta(minutes=5):
                self.buffer[p.id] = p
        self.buffer = {k: p for k, p in self.buffer.items() if p.created_utc >= now - timedelta(hours=3)}
        update_history(self.state, list(self.buffer.values()), now)
        hist = {t: [E.to_utc(v) for v in d.values()] for t, d in self.state.get("mentions", {}).items()}
        recent = [p for p in self.buffer.values() if p.created_utc >= now - timedelta(minutes=E.CLUSTER_WINDOW_MIN)]
        clusters = E.build_clusters(recent)
        open_now = E.is_market_open(now)
        alerted = self.state.setdefault("alerted", {})
        watch = self.state.setdefault("watch", {})
        signals = self.handle_news(posts, now)
        self.activate_pending(now)
        for c in clusters:
            base = E.baseline_rate(hist.get(c.ticker, []), c.first)
            if any(p.source == "stocktwits" for p in c.posts) and c.ticker in self.st_rates:
                base = max(base, self.st_rates[c.ticker])  # Stocktwits' own normal rate for this symbol
            c.baseline_per_hour = base
            c.rule = E.qualifies(c)
            if not c.rule:
                continue
            f = E.cluster_features(c)
            prob = E.score(self.model, f) if self.model else None
            f.update(signal_id=c.signal_id, origin="live", is_synthetic=0,
                     model_prob="" if prob is None else round(prob, 4), alerted=0)
            d = direction(f)
            prev = alerted.get(c.ticker)
            fresh = (prev is None or E.to_utc(prev["at"]) < now - timedelta(minutes=ALERT_COOLDOWN_MIN)
                     or prev.get("direction") != d)
            if self.model:
                strong = prob >= float(self.metrics.get("alert_threshold", 0.5))
            else:
                strong = (float(f["baseline_ratio"]) >= STRONG_RATIO and
                          (int(f["n_sources"]) >= 2 or int(f["has_primary_source"]) or
                           any(int(f[k]) for k in E.CATALYSTS)))
            if open_now and fresh and c.ticker not in watch and len(watch) < MAX_WATCHING:
                alerted[c.ticker] = {"at": E.iso(now), "signal_id": c.signal_id, "direction": d}
                watch[c.ticker] = {"signal_id": c.signal_id, "since": E.iso(now), "side": 1 if d == "Bullish" else -1,
                                   "strong": bool(strong),
                                   "features": {k: f[k] for k in ("ticker", "n_posts", "sentiment_mean")}}
                recent_msgs = [t for t in self.state.setdefault("watch_msgs", []) if E.to_utc(t) > now - timedelta(hours=1)]
                self.state["watch_msgs"] = recent_msgs
                if SEND_WATCH and strong and len(recent_msgs) < MAX_WATCH_MSGS_PER_HOUR:
                    if send({"embeds": [watch_embed(f, self.metrics)]}, self.dry_run):
                        f["alerted"] = 1
                        recent_msgs.append(E.iso(now))
            signals.append(f)
        self.check_entries(now)
        self.paper.manage(now, self.dry_run)
        E.append_rows(E.SIGNALS_CSV, E.SIGNAL_FIELDS, signals, key="signal_id")
        for t in list(alerted):
            if E.to_utc(alerted[t]["at"]) < now - timedelta(days=2):
                del alerted[t]
        self.state["last_run_utc"] = E.iso(now)
        if self.collector:
            self.state["stream_stats"] = dict(self.collector.stats)
        E.save_state(self.state)
        log.info("new_posts=%d buffered=%d clusters=%d qualifying=%d watching=%s market_open=%s streams=%s",
                 len(posts), len(self.buffer), len(clusters), len(signals), list(watch), open_now,
                 self.collector.stats if self.collector else "-")
        return signals

    def handle_news(self, posts: list[E.Post], now: datetime) -> list[dict]:
        """Company news about 1-2 stocks (Alpaca/Benzinga). Each ticker gets one
        price watch per session: right away in market hours, or from the next
        open for overnight / pre-market news (if within NEWS_CARRY_HOURS)."""
        by_t: dict[str, list[E.Post]] = {}
        starts: dict[datetime, datetime] = {}
        for p in posts:
            if not p.source.startswith("news/") or p.created_utc > now + timedelta(minutes=5):
                continue
            k = p.created_utc.replace(second=0, microsecond=0)
            if k not in starts:
                starts[k] = E.to_utc(E.next_session_open(k)[0])
            st = max(starts[k], p.created_utc)
            # too old for the next open, or its watch window already passed
            if st - p.created_utc > timedelta(hours=NEWS_CARRY_HOURS) or st + timedelta(minutes=WATCH_MINUTES) < now:
                continue
            for t in p.tickers:
                by_t.setdefault(t, []).append(p)
        done = self.state.setdefault("news_days", {})
        pending = self.state.setdefault("pending", {})
        out = []
        for t, ps in by_t.items():
            first = min(p.created_utc for p in ps)
            start = E.to_utc(E.next_session_open(first)[0])
            day = start.astimezone(E.ET).date().isoformat()
            if done.get(t) == day:
                continue
            done[t] = day
            c = E.Cluster(t, ps, rule="news", trigger=first)
            f = E.cluster_features(c)
            prob = E.score(self.model, f) if self.model else None
            f.update(signal_id="NEWS-" + c.signal_id, origin="live", is_synthetic=0,
                     model_prob="" if prob is None else round(prob, 4), alerted=0)
            out.append(f)
            pending[t] = {"signal_id": f["signal_id"], "since": E.iso(max(start, first)), "side": 0, "strong": True,
                          "features": {"ticker": t, "n_posts": f["n_posts"], "sentiment_mean": f["sentiment_mean"],
                                       "headline": ps[0].title[:200], "link": ps[0].url}}
        keep = (now - timedelta(days=3)).astimezone(E.ET).date().isoformat()
        self.state["news_days"] = {t: d for t, d in done.items() if d >= keep}
        return out

    def activate_pending(self, now: datetime) -> None:
        pending, watch = self.state.setdefault("pending", {}), self.state.setdefault("watch", {})
        for t, w in list(pending.items()):
            since = E.to_utc(w["since"])
            if since + timedelta(minutes=WATCH_MINUTES) < now:
                del pending[t]
            elif since <= now and E.is_market_open(now):
                if t not in watch and len(watch) < MAX_WATCHING:
                    watch[t] = w
                del pending[t]

    def entries_today(self, now: datetime) -> dict:
        day = now.astimezone(E.ET).date().isoformat()
        e = self.state.get("entries_day")
        if not e or e.get("day") != day:
            e = self.state["entries_day"] = {"day": day, "n": 0}
        return e

    def note_watch(self, now: datetime, t: str, result: str) -> None:
        """Why each watch ended, kept 3 days, for the evening recap."""
        wr = self.state.setdefault("watch_results", {})
        day = now.astimezone(E.ET).date().isoformat()
        wr.setdefault(day, {})[t] = result
        for d in [d for d in wr if d < (now - timedelta(days=3)).astimezone(E.ET).date().isoformat()]:
            del wr[d]

    def loss_limit_hit(self, now: datetime) -> bool:
        """Today's closed paper P&L plus what the open trades would lose at their stops."""
        day = E.iso(now)[:10]
        pap = E.read_csv(PAPER_TRADES_CSV, PAPER_FIELDS)
        done = float(pd.to_numeric(pap.loc[pap["opened_utc"].str[:10] == day, "pnl_usd"], errors="coerce").sum()) \
            if not pap.empty else 0.0
        open_risk = sum(self.paper.open_risk_usd(p) for p in self.state.get("paper", {}).values())
        if done - open_risk <= -DAILY_LOSS_LIMIT_USD:
            e = self.entries_today(now)
            if not e.get("loss_limit"):
                e["loss_limit"] = True
                send({"content": f"Daily loss limit (${DAILY_LOSS_LIMIT_USD:,.0f}) reached: ${done:+,.2f} closed, "
                                 f"${open_risk:,.2f} at risk in open trades. No new entries today. Paper trading only."},
                     self.dry_run)
                log.info("daily loss limit hit: closed $%.2f, open risk $%.2f", done, open_risk)
            return True
        return False

    def check_entries(self, now: datetime):
        watch = self.state.get("watch", {})
        if watch and self.loss_limit_hit(now):
            for t in watch:
                self.note_watch(now, t, "daily loss limit")
            watch.clear()
            return
        if self.entries_today(now)["n"] >= MAX_ENTRIES_PER_DAY:
            if watch:
                log.info("daily cap of %d entries reached; dropping %d watches", MAX_ENTRIES_PER_DAY, len(watch))
                for t in watch:
                    self.note_watch(now, t, "daily cap reached")
                watch.clear()
            return
        if watch and hasattr(self.bars_fn, "prefetch"):
            try:
                self.bars_fn.prefetch(list(watch), now)
            except Exception as e:
                log.warning("bulk bars: %s", e)
        open_now = E.is_market_open(now)
        cands = []
        for t, w in list(watch.items()):
            since = E.to_utc(w["since"])
            if now > since + timedelta(minutes=WATCH_MINUTES) or not open_now:
                log.info("watch %s expired without an entry", t)
                self.note_watch(now, t, "no entry within 60 min")
                del watch[t]
                continue
            try:
                bars = self.bars_fn(t)
            except Exception as e:
                log.warning("bars %s: %s", t, e)
                continue
            if bars.empty:
                continue
            done = bars[bars.index + T.BAR <= pd.Timestamp(now)]
            if "ref" not in w:  # price when the watch started = last completed bar's close
                prior = done[done.index + T.BAR <= pd.Timestamp(since)]
                if prior.empty:
                    continue
                w["ref"] = float(prior["Close"].iloc[-1])
            s, side = T.evaluate_either(done, since, float(w["ref"]))
            if s.stage == "entry":
                w["side"] = side  # price picks the direction
                h = hype(self.state, t, now)
                busy = float(h["spike"]) if h["mentions_60m"] >= HYPE_MIN_MENTIONS else 1.0
                h["priority"] = round(source_weight(self.metrics, h["first_source"]) *
                                      (1 + math.log10(max(busy, 1.0))), 3)
                h["_last"] = float(done["Close"].iloc[-1])
                cands.append((t, w, s, h))
            elif s.stage == "rejected" or side == 0:
                log.info("watch %s ended without an entry: %s", t, s.reason)
                self.note_watch(now, t, (s.reason or "rejected").replace("_", " "))
                del watch[t]
        # several setups in the same cycle: strongest hype spike (weighted by source) first
        for t, w, s, h in sorted(cands, key=lambda c: -c[3]["priority"]):
            watch.pop(t, None)
            last = h.pop("_last")
            risk = abs(s.entry_price - s.stop)
            age = (now - s.entry_time - T.BAR).total_seconds() / 60  # since the entry bar closed
            # A setup found late (e.g. the scan started after it triggered) is not traded: the
            # price has moved on, so the planned entry, stop and size no longer hold.
            stale = ""
            if age > STALE_ENTRY_MINUTES:
                stale = f"setup confirmed {age:.0f} min ago"
            elif risk > 0 and (int(w["side"]) * (last - s.stop) <= 0 or abs(last - s.entry_price) > risk):
                stale = "price already moved more than 1R from the entry"
            cap = self.entries_today(now)
            row = {"signal_id": w["signal_id"], "ticker": t, "side": w["side"], "entry_utc": E.iso(s.entry_time),
                   "entry": round(s.entry_price, 4), "stop": round(s.stop, 4), "rvol": round(s.rvol or 0, 2),
                   "impulse_pct": round(s.impulse_pct or 0, 2), "watch_since": w["since"],
                   "headline": (w["features"].get("headline") or "")[:200], **h}
            if stale:
                log.info("ENTRY %s skipped: %s", t, stale)
                row.update(sent=0, paper="", skipped=stale)
                self.note_watch(now, t, "skipped, " + stale)
                E.append_rows(LIVE_ENTRIES_CSV, LIVE_ENTRY_FIELDS, [row], key="signal_id")
                continue
            why = self.paper.untradable(t, int(w["side"]))
            if why:
                log.info("ENTRY %s not alerted: %s", t, why)
                row.update(sent=0, paper="", skipped="untradable: " + why)
                self.note_watch(now, t, "not alerted, " + why)
                E.append_rows(LIVE_ENTRIES_CSV, LIVE_ENTRY_FIELDS, [row], key="signal_id")
                continue
            if self.paper.enabled and self.loss_limit_hit(now):
                row.update(sent=0, paper="", skipped="daily loss limit")
                self.note_watch(now, t, "daily loss limit")
                E.append_rows(LIVE_ENTRIES_CSV, LIVE_ENTRY_FIELDS, [row], key="signal_id")
                continue
            if cap["n"] >= MAX_ENTRIES_PER_DAY:
                row.update(sent=0, paper="", skipped="daily cap reached")
                self.note_watch(now, t, "daily cap reached")
                E.append_rows(LIVE_ENTRIES_CSV, LIVE_ENTRY_FIELDS, [row], key="signal_id")
                continue
            conf = min(max((float(h["priority"]) - 1.0) / 2.0, 0.0), 1.0)  # hype spike x source weight -> 0..1
            h["confidence"] = row["confidence"] = round(conf, 2)
            note = self.paper.open(t, int(w["side"]), s, w["signal_id"], now, conf)
            emb = entry_embed({**w["features"], **h}, s, int(w["side"]), self.metrics)
            if note:
                emb["description"] += f"\n**Alpaca paper:** {note} (fake money)."
            sent = send({"embeds": [emb]}, self.dry_run)
            log.info("ENTRY %s side=%s at %.2f stop %.2f spike=%s first=%s sent=%s", t, w["side"], s.entry_price,
                     s.stop, h["spike"], h["first_source"], sent)
            row.update(sent=int(sent), paper=note, skipped="")
            E.append_rows(LIVE_ENTRIES_CSV, LIVE_ENTRY_FIELDS, [row], key="signal_id")
            self.note_watch(now, t, "ENTRY " + ("long" if w["side"] > 0 else "short"))
            cap["n"] += 1
            if cap["n"] >= MAX_ENTRIES_PER_DAY:
                log.info("daily cap of %d entries reached", MAX_ENTRIES_PER_DAY)
                for x in watch:
                    self.note_watch(now, x, "daily cap reached")
                watch.clear()


class Paper:
    """Places and manages Alpaca paper trades for ENTRY alerts, following the
    alert's plan: market entry with a protective stop, out after 60 minutes if
    not at least +0.5R, otherwise out at 15:55 ET. Only touches symbols it opened
    itself (tracked in state['paper']); never holds overnight."""

    def __init__(self, state: dict, enabled: bool):
        self.state = state
        self.enabled = bool(enabled and PAPER_TRADING and E.alpaca_headers())
        self.pos = state.setdefault("paper", {})

    def _req(self, method: str, path: str, **kw):
        import requests

        r = requests.request(method, PAPER_API + path, headers=E.alpaca_headers(), timeout=20, **kw)
        if r.status_code >= 300:
            raise RuntimeError(f"alpaca paper {method} {path}: HTTP {r.status_code} {r.text[:300]}")
        return r.json() if r.text.strip() else {}

    @staticmethod
    def open_risk_usd(p: dict) -> float:
        if p.get("filled_qty"):
            return max(0.0, (float(p["entry_fill"]) - float(p["stop"])) * p["side"] * float(p["filled_qty"]))
        return float(p.get("notional", 0)) * float(p.get("stop_pct", 0))

    def untradable(self, t: str, side: int) -> str:
        """Why Alpaca can't take this trade ('' if it can). Checked before an ENTRY alert."""
        if not self.enabled:
            return ""
        if side < 0 and not ALLOW_SHORT:
            return "shorting is switched off"
        try:
            a = self._req("GET", f"/assets/{t}")
        except Exception as e:
            log.warning("paper asset %s: %s", t, e)
            return ""  # can't tell: let the alert go out
        if not a.get("tradable"):
            return f"Alpaca can't trade this stock ({a.get('exchange') or 'not listed'})"
        if side < 0 and not (a.get("shortable") and a.get("easy_to_borrow")):
            return "not available to short on Alpaca"
        return ""

    def open(self, t: str, side: int, s: T.Setup, signal_id: str, now: datetime, confidence: float = 0.0) -> str:
        """Market order in whole shares: $5,000 for the weakest setup up to $25,000
        for the strongest hype spike. The stop is a separate order once filled."""
        if not self.enabled or t in self.pos:
            return ""
        if side < 0 and not ALLOW_SHORT:
            return "no paper trade: shorting is switched off"
        notional = MIN_POSITION_USD + (MAX_POSITION_USD - MIN_POSITION_USD) * max(0.0, min(confidence, 1.0))
        qty = int(notional / s.entry_price)
        if qty < 1:
            return "no paper trade: one share costs more than the position size"
        stop_pct = abs(s.entry_price - s.stop) / s.entry_price
        try:
            acct = self._req("GET", "/account")
            if acct.get("trading_blocked") or acct.get("account_blocked"):
                return "paper account blocked"
            a = self._req("GET", f"/assets/{t}")
            if not a.get("tradable"):
                return f"no paper trade: Alpaca can't trade this stock ({a.get('exchange') or 'not listed'})"
            if side < 0:
                if not (a.get("shortable") and a.get("easy_to_borrow")):
                    return "no paper trade: not available to short on Alpaca"
            o = self._req("POST", "/orders", json={
                "symbol": t, "qty": str(qty), "side": "buy" if side > 0 else "sell", "type": "market",
                "time_in_force": "day", "client_order_id": f"enc-{signal_id}-{int(now.timestamp())}"[:48]})
        except Exception as e:
            log.warning("paper order %s: %s", t, e)
            return "order failed"
        notional = qty * s.entry_price
        self.pos[t] = {"order_id": o["id"], "signal_id": signal_id, "side": side, "notional": round(notional, 2),
                       "stop_pct": round(stop_pct, 5), "planned_entry": round(s.entry_price, 4),
                       "stop": round(s.stop, 2), "risk": abs(s.entry_price - s.stop), "opened_utc": E.iso(now)}
        log.info("PAPER %s %s %d sh ($%.0f) @ market, stop %.2f", "BUY" if side > 0 else "SHORT", t, qty, notional, s.stop)
        return (f"{'bought' if side > 0 else 'shorted'} {qty} shares (about ${notional:,.0f}), stop {s.stop:.2f}, "
                f"about ${notional * stop_pct:,.0f} at risk")

    def _close(self, t: str, p: dict, reason: str) -> None:
        if p.get("closing_id"):
            return
        if p.get("stop_id"):
            try:
                self._req("DELETE", f"/orders/{p['stop_id']}")
            except Exception:
                pass
        try:
            o = self._req("POST", "/orders", json={"symbol": t, "qty": str(p["filled_qty"]),
                                                   "side": "sell" if p["side"] > 0 else "buy",
                                                   "type": "market", "time_in_force": "day"})
            p["closing_id"], p["exit_reason"] = o["id"], reason
        except Exception as e:  # the stop cancel may still be pending; next cycle retries
            log.warning("paper close %s: %s", t, e)

    def _record(self, t: str, p: dict, exit_fill: float, reason: str, at: str, dry_run: bool) -> None:
        entry, qty, side = float(p["entry_fill"]), float(p["filled_qty"]), p["side"]
        r = (exit_fill - entry) * side / p["risk"] if p["risk"] else 0.0
        row = {"signal_id": p["signal_id"], "ticker": t, "side": side, "qty": qty,
               "opened_utc": p["opened_utc"], "planned_entry": p["planned_entry"], "entry_fill": entry,
               "stop": p["stop"], "closed_utc": at, "exit_fill": exit_fill, "exit_reason": reason,
               "r": round(r, 3), "pnl_usd": round((exit_fill - entry) * side * qty, 2)}
        E.append_rows(PAPER_TRADES_CSV, PAPER_FIELDS, [row], key="signal_id")
        pap = E.read_csv(PAPER_TRADES_CSV, PAPER_FIELDS)
        bal = ACCOUNT_USD + float(pd.to_numeric(pap["pnl_usd"], errors="coerce").sum())
        send({"content": f"PAPER EXIT {t}: {reason}, ${row['pnl_usd']:+,.2f} ({row['r']:+.2f}R). "
                         f"Paper balance: ${bal:,.2f} of ${ACCOUNT_USD:,.0f}. Fake money, not financial advice."},
             dry_run)
        log.info("PAPER EXIT %s %s $%.2f r=%.2f", t, reason, row["pnl_usd"], r)

    def manage(self, now: datetime, dry_run: bool) -> None:
        if not self.enabled or not self.pos:
            return
        et = now.astimezone(E.ET)
        sess = E.market_session_at(now)
        late = sess is None or now >= sess[1] - timedelta(minutes=5)
        for t, p in list(self.pos.items()):
            try:
                if "entry_fill" not in p:
                    o = self._req("GET", f"/orders/{p['order_id']}")
                    if o["status"] in ("canceled", "expired", "rejected"):
                        log.info("paper %s entry %s", t, o["status"])
                        del self.pos[t]
                        continue
                    if o["status"] != "filled":
                        continue
                    p["entry_fill"], p["filled_qty"] = float(o["filled_avg_price"]), int(float(o["filled_qty"]))
                    p["risk"] = abs(p["entry_fill"] - p["stop"]) or p["risk"]
                if p.get("stop_id") and not p.get("closing_id"):
                    so = self._req("GET", f"/orders/{p['stop_id']}")
                    if so["status"] == "filled":
                        self._record(t, p, float(so["filled_avg_price"]), "stop", so["filled_at"], dry_run)
                        del self.pos[t]
                        continue
                opened_day = E.to_utc(p["opened_utc"]).astimezone(E.ET).date()
                if not p.get("closing_id") and (late or opened_day != et.date()):
                    # never held overnight: anything left from an earlier day (or near the close) goes now;
                    # outside hours the market order waits for the next open
                    self._close(t, p, "close of day" if opened_day == et.date() else "left open overnight")
                    continue
                if not p.get("stop_id") and not p.get("closing_id"):
                    if (p["entry_fill"] - p["stop"]) * p["side"] <= 0:
                        self._close(t, p, "filled past the stop")
                    else:
                        try:
                            st = self._req("POST", "/orders", json={"symbol": t, "qty": str(p["filled_qty"]),
                                                                    "side": "sell" if p["side"] > 0 else "buy",
                                                                    "type": "stop", "stop_price": f"{p['stop']:.2f}",
                                                                    "time_in_force": "day"})
                            p["stop_id"] = st["id"]
                        except Exception as e:
                            # e.g. "stop price must be less than current price": the price is already through
                            # the stop, so get out now instead of holding an unprotected position
                            log.warning("paper stop %s rejected (%s); closing at market", t, e)
                            self._close(t, p, "stop rejected, price past the stop")
                    continue
                if p.get("closing_id"):
                    c = self._req("GET", f"/orders/{p['closing_id']}")
                    if c["status"] == "filled":
                        self._record(t, p, float(c["filled_avg_price"]), p["exit_reason"], c["filled_at"], dry_run)
                        del self.pos[t]
                    elif c["status"] in ("canceled", "expired", "rejected"):
                        p.pop("closing_id")
                    continue
                if now >= E.to_utc(p["opened_utc"]) + timedelta(minutes=60) and not p.get("time_checked"):
                    p["time_checked"] = True
                    pos = self._req("GET", f"/positions/{t}")
                    if (float(pos["current_price"]) - p["entry_fill"]) * p["side"] / p["risk"] < 0.5:
                        self._close(t, p, "60-minute time stop")
            except Exception as e:
                log.warning("paper manage %s: %s", t, e)


def recap(dry_run: bool, now: datetime | None = None, day_bars=None) -> dict | None:
    """Evening Discord post: today's calls and paper results, the most hyped
    stocks, the biggest movers that had news/chatter, and what the scanner missed
    (with the reason each watch ended)."""
    now = E.to_utc(now or E.utc_now())
    sess = E.sessions_between(now - timedelta(days=1), now)
    day = now.astimezone(E.ET).date()
    if sess.empty or not any(o.astimezone(E.ET).date() == day for o in sess["market_open"]):
        log.info("recap: no session today")
        return None
    dstr = day.isoformat()
    state = E.load_state()
    sig = E.read_csv(E.SIGNALS_CSV, E.SIGNAL_FIELDS)
    sig = sig[pd.to_datetime(sig["signal_utc"], utc=True).dt.tz_convert(E.ET).dt.date == day] if not sig.empty else sig
    tickers = sorted(set(sig["ticker"])) if not sig.empty else []
    # day move = today's close vs previous close
    moves: dict[str, float] = {}
    if tickers:
        bars = (day_bars or (lambda ts: E.alpaca_bars_multi(ts, now - timedelta(days=7), now, "1Day")))(tickers)
        for t, b in bars.items():
            b = b[[i.tz_convert(E.ET).date() <= day for i in b.index]]
            if len(b) >= 2 and b.index[-1].tz_convert(E.ET).date() == day:
                moves[t] = round((float(b["Close"].iloc[-1]) / float(b["Close"].iloc[-2]) - 1) * 100, 1)
    results = (state.get("watch_results") or {}).get(dstr, {})
    lines = []
    ent = E.read_csv(LIVE_ENTRIES_CSV, LIVE_ENTRY_FIELDS)
    ent = ent[(ent["entry_utc"].str[:10] == E.iso(now)[:10]) & (ent["sent"] == "1")] if not ent.empty else ent
    paper = E.read_csv(PAPER_TRADES_CSV, PAPER_FIELDS)
    pr = dict(zip(paper["signal_id"], paper["r"])) if not paper.empty else {}
    lines.append("**Today's calls**")
    if ent.empty:
        lines.append("None - no setup confirmed.")
    for _, e in ent.iterrows():
        side = "LONG" if int(float(e["side"])) > 0 else "SHORT"
        res = (f"paper {float(pr[e['signal_id']]):+.2f}R" if e["signal_id"] in pr and str(pr[e["signal_id"]]) != ""
               else "no paper result")
        hy = (f"hype {float(e['spike']):.0f}x" if int(float(e["mentions_60m"] or 0)) >= HYPE_MIN_MENTIONS
              else "no chatter spike")
        lines.append(f"{e['ticker']} {side} @ {float(e['entry']):.2f} - {res}; day {moves.get(e['ticker'], 0):+.1f}%; "
                     f"{hy}, first on {e['first_source'] or 'n/a'}")
    hyp = []
    for t in tickers:
        h = _peak_hype(state, t, day)
        if h and h[1] >= HYPE_MIN_MENTIONS:
            hyp.append((h[0], h[1], t))
    hyp.sort(reverse=True)
    lines += ["", "**Most hyped** (peak hour vs normal)"]
    lines += [f"{t}: {sp:.0f}x ({n}/hr) - day {moves[t]:+.1f}%" if t in moves else f"{t}: {sp:.0f}x ({n}/hr)"
              for sp, n, t in hyp[:5]] or ["Not enough chatter history yet."]
    big = sorted(((abs(m), t, m) for t, m in moves.items()), reverse=True)
    lines += ["", "**Biggest movers that had news or chatter**"]
    for _, t, m in big[:5]:
        lines.append(f"{t} {m:+.1f}% - {results.get(t, 'not watched (outside the watch window)')}")
    missed = [(t, m) for _, t, m in big if abs(m) >= 5 and not str(results.get(t, "")).startswith("ENTRY")]
    why: dict[str, int] = {}
    for t, _ in missed:
        r = results.get(t, "not watched")
        why[r] = why.get(r, 0) + 1
    lines += ["", f"**Missed:** {len(missed)} stocks with news/chatter moved 5%+ without a call"
              + (": " + ", ".join(f"{n} {r}" for r, n in sorted(why.items(), key=lambda x: -x[1])) if why else ".")]
    emb = {"title": f"Daily recap {dstr}", "description": "\n".join(lines)[:3900], "color": 0x5865F2,
           "footer": {"text": "EarlyNewsChecker | research and paper trading, not financial advice"}}
    send({"embeds": [emb]}, dry_run)
    return emb


def _peak_hype(state: dict, t: str, day) -> tuple[float, int] | None:
    m = state.get("mentions", {}).get(t, {})
    ts = sorted(E.to_utc(v) for v in m.values())
    today = [x for x in ts if x.astimezone(E.ET).date() == day]
    if not today:
        return None
    base = E.baseline_rate(ts, today[0])  # the week before today's first mention
    n, j = 0, 0
    for i, x in enumerate(today):  # busiest 60-minute window
        while today[j] <= x - timedelta(minutes=60):
            j += 1
        n = max(n, i - j + 1)
    return round(n / base, 1), n


def commit_dataset() -> None:
    """Used by --loop on GitHub Actions to save progress during the day."""
    if os.getenv("GITHUB_ACTIONS") != "true":
        return
    branch = os.getenv("GITHUB_REF_NAME", "main")
    cmds = [["git", "add", "dataset/"], ["git", "commit", "-qm", "scan: dataset update [skip ci]"],
            ["git", "pull", "-q", "--rebase", "-X", "theirs", "origin", branch], ["git", "push", "-q", "origin", f"HEAD:{branch}"]]
    for c in cmds:
        r = subprocess.run(c, capture_output=True, text=True)
        if r.returncode and c[1] != "commit":
            log.error("%s failed: %s", " ".join(c), r.stderr[-300:])
            if c[1] == "pull":
                subprocess.run(["git", "rebase", "--abort"], capture_output=True)
            return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test-alert", action="store_true")
    ap.add_argument("--recap", action="store_true", help="post the evening recap")
    ap.add_argument("--max-minutes", type=float, default=345)
    ap.add_argument("--commit-every", type=float, default=30)
    a = ap.parse_args()
    if a.test_alert:
        return 0 if send({"content": "EarlyNewsChecker TEST message - not a trading alert."}, dry_run=False) else 1
    if a.recap:
        recap(a.dry_run)
        return 0
    sc = Scanner(a.dry_run, stream=a.loop)
    if not a.loop:
        sc.cycle()
        return 0
    t0 = last_commit = time.time()
    finished = False
    while time.time() - t0 < a.max_minutes * 60:
        now = E.utc_now()
        nxt_open, close = E.next_session_open(now)  # current session if open
        if nxt_open - now > timedelta(hours=2.5) or now > close + timedelta(minutes=15):
            log.info("outside pre-market/regular hours (next open %s); stopping", E.iso(nxt_open))
            finished = True
            break
        try:
            sc.cycle(now)
        except Exception as e:
            log.exception("cycle failed: %s", e)
        if time.time() - last_commit > a.commit_every * 60:
            commit_dataset()
            last_commit = time.time()
        time.sleep(POLL_SECONDS)
    if sc.collector:
        sc.collector.stop.set()
    if not finished:  # GitHub's 6-hour job limit came first: scan.yml starts a follow-on run
        log.info("time limit reached before the close; asking for a continuation run")
        open("CONTINUE_SCAN", "w").write(E.iso(E.utc_now()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
