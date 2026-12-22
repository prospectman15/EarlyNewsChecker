#!/usr/bin/env python3
"""
backfill.py - build REAL historical training data from Reddit archives.

For each subreddit it pages through EVERY post in the date range (not a ticker
search, so it discovers tickers beyond any watchlist), then:
  - finds tickers in each post with the same rules as the live scanner,
  - builds clusters across all subreddits with engine.build_clusters,
  - fetches comments for strong single posts (agreement test),
  - writes qualifying clusters to dataset/signals.csv (origin=backfill),
  - computes outcomes with the NYSE calendar into dataset/outcomes.csv,
  - logs per-day/per-subreddit counts to dataset/backfill_log.csv.

Archives: Arctic Shift first, PullPush as fallback. The log records which one
answered, so "0 posts" can never be silent again.

Usage:
  python backfill.py --start 2025-06-01 --end 2025-09-01
  python backfill.py --days 30 --subs wallstreetbets,stocks
  python backfill.py --outcomes-only     # fill outcomes for signals still pending
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta

import pandas as pd

import engine as E

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("backfill")

ARCTIC = "https://arctic-shift.photon-reddit.com/api"
PULLPUSH = "https://api.pullpush.io/reddit/search"
PAUSE = 2.0  # seconds between archive requests
POSTS_CACHE = E.os.path.join(E.DATA_DIR, "reddit_posts.csv.gz")  # raw posts with tickers, so reruns never refetch
POST_FIELDS = ["id", "source", "created_utc", "title", "body", "url", "score", "num_comments", "tickers"]


# ------------------------------------------------------------------ archives
def _to_post(d: dict, sub: str) -> E.Post:
    return E.Post(
        id=f"t3_{d.get('id')}", source=f"reddit/{sub}",
        created_utc=E.to_utc(int(float(d.get("created_utc", 0)))),
        title=d.get("title") or "", body=d.get("selftext") or "",
        url="https://www.reddit.com" + d["permalink"] if d.get("permalink") else (d.get("url") or ""),
        score=int(d.get("score") or 0), num_comments=int(d.get("num_comments") or 0),
    )


def arctic_posts(sub: str, start: datetime, end: datetime) -> list[dict]:
    rows, after = [], int(start.timestamp())
    while True:
        r = E.http_get(f"{ARCTIC}/posts/search", params={
            "subreddit": sub, "after": after, "before": int(end.timestamp()),
            "limit": 100, "sort": "asc"})
        batch = r.json().get("data") or []
        rows += batch
        if len(batch) < 100:
            return rows
        nxt = int(float(batch[-1]["created_utc"]))
        if nxt <= after:
            return rows
        after = nxt
        time.sleep(PAUSE)


def pullpush_posts(sub: str, start: datetime, end: datetime) -> list[dict]:
    rows, after = [], int(start.timestamp())
    while True:
        r = E.http_get(f"{PULLPUSH}/submission/", params={
            "subreddit": sub, "after": after, "before": int(end.timestamp()),
            "size": 100, "sort": "asc", "sort_type": "created_utc"})
        batch = r.json().get("data") or []
        rows += batch
        if len(batch) < 100:
            return rows
        nxt = int(float(batch[-1]["created_utc"]))
        if nxt <= after:
            return rows
        after = nxt
        time.sleep(PAUSE)


def arctic_comments(post: E.Post, limit: int = 50) -> list[str]:
    r = E.http_get(f"{ARCTIC}/comments/search", params={
        "link_id": post.id, "limit": min(limit, 100)})
    data = sorted(r.json().get("data") or [], key=lambda c: -int(c.get("score") or 0))
    return [c.get("body", "") for c in data[:limit]]


def load_cache() -> tuple[dict[str, E.Post], set[tuple[str, str]]]:
    """Cached posts plus the (day, subreddit) pairs already fetched successfully."""
    posts: dict[str, E.Post] = {}
    if E.os.path.exists(POSTS_CACHE):
        df = pd.read_csv(POSTS_CACHE, dtype=str, keep_default_na=False)
        for r in df.itertuples(index=False):
            posts[r.id] = E.Post(id=r.id, source=r.source, created_utc=E.to_utc(r.created_utc), title=r.title,
                                 body=r.body, url=r.url, score=int(r.score or 0), num_comments=int(r.num_comments or 0),
                                 tickers=[t for t in r.tickers.split("|") if t])
    done: set[tuple[str, str]] = set()
    log_df = E.read_csv(E.BACKFILL_LOG_CSV, E.BACKFILL_LOG_FIELDS)
    if not log_df.empty:
        ok = log_df[log_df["archive"] != "none"]
        done = set(zip(ok["day"], ok["subreddit"]))
    return posts, done


def save_cache(posts: dict[str, E.Post]) -> None:
    rows = [{"id": p.id, "source": p.source, "created_utc": E.iso(p.created_utc), "title": p.title,
             "body": p.body[:2000], "url": p.url, "score": p.score, "num_comments": p.num_comments,
             "tickers": "|".join(p.tickers)} for p in sorted(posts.values(), key=lambda p: p.created_utc)]
    E.os.makedirs(E.DATA_DIR, exist_ok=True)
    pd.DataFrame(rows, columns=POST_FIELDS).to_csv(POSTS_CACHE, index=False, compression="gzip")


def fetch_day(sub: str, day_start: datetime) -> tuple[list[E.Post], str, str]:
    day_end = day_start + timedelta(days=1)
    for name, fn in (("arctic_shift", arctic_posts), ("pullpush", pullpush_posts)):
        try:
            rows = fn(sub, day_start, day_end)
        except Exception as e:
            log.warning("%s r/%s %s: %s", name, sub, day_start.date(), e)
            continue
        if rows:
            return [_to_post(d, sub) for d in rows], name, ""
    return [], "none", "both archives returned 0 or failed"


# ------------------------------------------------------------------ stocktwits history
ST_UNIVERSE = """
AAPL MSFT NVDA AMD TSLA AMZN GOOGL META NFLX INTC MU AVGO SMCI PLTR CRWV COIN MSTR HOOD SOFI GME AMC
RIVN LCID NIO F GM BA UAL DAL AAL CCL NCLH UBER LYFT SNAP PINS RDDT SHOP PYPL SQ AFRM UPST MARA RIOT CLSK
HIMS NVO LLY PFE MRNA BNTX VKTX CRSP DNA OPEN SOUN BBAI AI IONQ RGTI QBTS QUBT ASTS RKLB LUNR ACHR JOBY
DJT NKLA PLUG FCEL CHPT QS ENPH FSLR RUN XOM OXY CVX DIS WBD PARA ROKU SPOT ABNB DASH NET SNOW CRWD PANW
ZS DDOG MDB ORCL CRM ADBE NOW IBM QCOM ARM TSM ASML SMH MRVL ON WOLF CVNA KSS M GPS TGT WMT COST JD BABA
PDD BIDU LI XPEV DKNG PENN CHWY WOOF BYND TLRY CGC ACB SNDL OKLO SMR NNE VST CEG CELH ELF NKE LULU SBUX
""".split()


def stocktwits_history(sym: str, since: datetime, max_pages: int = 60) -> list[E.Post]:
    posts, mx = [], None
    for _ in range(max_pages):
        r = E.http_get(f"https://api.stocktwits.com/api/2/streams/symbol/{sym}.json",
                       params={"max": mx} if mx else None, tries=3)
        msgs = r.json().get("messages", [])
        if not msgs:
            break
        for m in msgs:
            sent = ((m.get("entities") or {}).get("sentiment") or {}).get("basic") or ""
            posts.append(E.Post(id=f"st_{m['id']}", source="stocktwits", created_utc=E.to_utc(m["created_at"]),
                                title=(m.get("body") or "")[:140],
                                body=(m.get("body") or "") + (f" {sent.lower()}" if sent else ""),
                                url=f"https://stocktwits.com/message/{m['id']}",
                                score=int((m.get("likes") or {}).get("total") or 0), tickers=[sym]))
        mx = msgs[-1]["id"] - 1
        if posts[-1].created_utc < since:
            break
        time.sleep(0.6)
    return [p for p in posts if p.created_utc >= since]


def backfill_stocktwits(symbols: list[str], days: int) -> dict:
    """Recent history only (Stocktwits pages back ~1-3 weeks per symbol).
    Signals use the same clustering, baselines and outcome rules."""
    global POSTS_CACHE
    POSTS_CACHE = E.os.path.join(E.DATA_DIR, "stocktwits_posts.csv.gz")
    valid = E.refresh_valid_tickers()
    cache, _ = load_cache()
    since = E.utc_now() - timedelta(days=days + 7)
    have = {}
    for p in cache.values():
        for t in p.tickers:
            have.setdefault(t, []).append(p.created_utc)
    fetched = 0
    for i, sym in enumerate([s for s in dict.fromkeys(symbols) if s in valid]):
        try:
            newest = max(have.get(sym, [since]))
            ps = stocktwits_history(sym, max(since, newest - timedelta(hours=1)))
        except Exception as e:
            log.warning("stocktwits %s: %s", sym, e)
            if "429" in str(e):
                log.warning("rate limited; sleeping 10 min")
                time.sleep(600)
            continue
        for p in ps:
            cache[p.id] = p
        fetched += len(ps)
        log.info("[%d/%d] %s: %d messages back to %s", i + 1, len(symbols), sym, len(ps),
                 E.iso(min(p.created_utc for p in ps)) if ps else "-")
    save_cache(cache)
    posts = list(cache.values())
    hist: dict[str, list[datetime]] = {}
    for p in posts:
        for t in p.tickers:
            hist.setdefault(t, []).append(p.created_utc)
    signals = []
    by_t: dict[str, list[E.Post]] = {}
    for p in posts:
        by_t.setdefault(p.tickers[0], []).append(p)
    for t, ps in by_t.items():
        for c in E.burst_clusters(ps, t, hist[t]):
            f = E.cluster_features(c)
            f.update(signal_id="ST-" + c.ticker + "-" + str(int(c.trigger.timestamp())), origin="backfill_stocktwits",
                     is_synthetic=0, model_prob="", alerted=0)
            signals.append(f)
    written = E.append_rows(E.SIGNALS_CSV, E.SIGNAL_FIELDS, signals, key="signal_id")
    log.info("stocktwits: messages fetched=%d cached=%d signals=%d new=%d", fetched, len(cache), len(signals), written)
    return {"posts_fetched": fetched, "posts_with_ticker": len(cache), "signals": len(signals), "new_signal_rows": written}


# ------------------------------------------------------------------ alpaca news history
def backfill_news(days: int, max_symbols_per_item: int = 2) -> dict:
    """Every Alpaca (Benzinga) headline about 1-2 listed stocks becomes a post.
    Headlines on the same ticker within 60 min form one event; each event is a
    signal (rule 'news'), labelled with 5-minute Alpaca bars."""
    valid = E.refresh_valid_tickers()
    end = E.utc_now() - timedelta(days=2)
    start = end - timedelta(days=days)
    items = []
    day = start
    while day < end:  # a day at a time so progress is visible and failures are local
        try:
            got = E.alpaca_news(day, min(day + timedelta(days=1), end))
        except Exception as e:
            log.warning("news %s: %s", day.date(), e)
            got = []
        items += got
        log.info("news %s: %d items", day.date(), len(got))
        day += timedelta(days=1)
    names = E.ticker_names()
    posts = []
    for n in items:
        text = f"{n.get('headline') or ''} {n.get('summary') or ''}"
        syms = [s for s in (n.get("symbols") or []) if s in valid and E.news_is_about(s, text, names)]
        if not syms or len(n.get("symbols") or []) > max_symbols_per_item:
            continue
        posts.append(E.Post(id=f"news_{n['id']}", source=f"news/{(n.get('source') or 'alpaca').lower()}",
                            created_utc=E.to_utc(n["created_at"]), title=n.get("headline") or "",
                            body=n.get("summary") or "", url=n.get("url") or "", tickers=syms))
    signals = []
    for c in E.build_clusters(posts):
        c.rule, c.trigger = "news", min(p.created_utc for p in c.posts)
        f = E.cluster_features(c)
        f.update(signal_id="NEWS-" + c.signal_id, origin="backfill_news", is_synthetic=0, model_prob="", alerted=0)
        signals.append(f)
    written = E.append_rows(E.SIGNALS_CSV, E.SIGNAL_FIELDS, signals, key="signal_id")
    log.info("news: items=%d single-stock posts=%d events=%d new=%d", len(items), len(posts), len(signals), written)
    return {"posts_fetched": len(items), "posts_with_ticker": len(posts), "signals": len(signals), "new_signal_rows": written}


class AlpacaBarCache:
    """5-minute Alpaca bars, one download per ticker for the whole period."""

    def __init__(self, start: datetime, end: datetime):
        self.start, self.end, self.cache = start, end, {}

    def __call__(self, ticker, start=None, end=None, interval=None):
        if ticker not in self.cache:
            try:
                self.cache[ticker] = E.alpaca_bars(ticker, self.start, self.end, "5Min")
            except Exception as e:
                log.warning("alpaca bars %s: %s", ticker, e)
                self.cache[ticker] = pd.DataFrame()
        df = self.cache[ticker]
        if df.empty or start is None:
            return df
        return df[(df.index >= pd.Timestamp(E.to_utc(start))) & (df.index <= pd.Timestamp(E.to_utc(end)))]


# ------------------------------------------------------------------ prices
class BarCache:
    """Downloads each ticker's bars once per resolution for the whole range."""

    def __init__(self):
        self.cache: dict[tuple[str, str], pd.DataFrame] = {}

    def __call__(self, ticker, start, end, interval):
        key = (ticker, interval)
        df = self.cache.get(key)
        if df is None or df.empty or df.index.min() > pd.Timestamp(E.to_utc(start)) or df.index.max() < pd.Timestamp(E.to_utc(end)) - pd.Timedelta(days=4):
            lo = E.to_utc(start) - timedelta(days=3)
            hi = E.to_utc(end) + timedelta(days=3)
            if df is not None and not df.empty:
                lo = min(lo, df.index.min().to_pydatetime())
                hi = max(hi, df.index.max().to_pydatetime())
            try:
                df = E.get_bars(ticker, lo, hi, interval)
            except Exception as e:
                log.warning("prices %s %s: %s", ticker, interval, e)
                df = pd.DataFrame()
            self.cache[key] = df
        if df.empty:
            return df
        return df[(df.index >= pd.Timestamp(E.to_utc(start))) & (df.index <= pd.Timestamp(E.to_utc(end)))]


def fill_outcomes(bars_fn=None) -> int:
    """Compute outcomes for every signal that has none yet (or is still pending)."""
    sig = E.read_csv(E.SIGNALS_CSV, E.SIGNAL_FIELDS)
    resolution = None
    out = E.read_csv(E.OUTCOMES_CSV, E.OUTCOME_FIELDS)
    done = set(out.loc[out["status"].isin(["ok", "no_price"]), "signal_id"]) if not out.empty else set()
    todo = sig[~sig["signal_id"].isin(done)] if not sig.empty else sig
    if bars_fn is None and E.alpaca_headers() and not todo.empty:
        t = pd.to_datetime(todo["signal_utc"], utc=True)
        bars_fn = AlpacaBarCache(t.min().to_pydatetime() - timedelta(days=10), E.utc_now())
        resolution = "5m"
    bars_fn = bars_fn or BarCache()
    rows = []
    for _, s in todo.iterrows():
        o = E.compute_outcome(s["ticker"], E.to_utc(s["signal_utc"]), bars_fn=bars_fn, resolution=resolution)
        o["signal_id"] = s["signal_id"]
        rows.append(o)
    if rows:
        E.upsert_outcomes(rows)
    st = pd.Series([r["status"] for r in rows]).value_counts().to_dict() if rows else {}
    log.info("outcomes computed: %d %s", len(rows), st)
    return len(rows)


# ------------------------------------------------------------------ main
def backfill(subs: list[str], start: datetime, end: datetime, max_comment_posts: int = 300) -> dict:
    valid = E.refresh_valid_tickers()
    run_utc = E.iso(E.utc_now())
    base_start = start - timedelta(days=7)  # extra week for per-ticker baselines
    cache, done = load_cache()
    log_rows = []
    failures = 0
    day = base_start
    while day < end:
        for sub in subs:
            key = (day.date().isoformat(), sub)
            if key in done:
                continue
            ps, archive, note = fetch_day(sub, day)
            in_range = [p for p in ps if day <= p.created_utc < day + timedelta(days=1)]
            for p in in_range:
                p.tickers = E.extract_tickers(p.text, valid)[:3]
            with_t = [p for p in in_range if p.tickers]
            for p in with_t:
                cache[p.id] = p
            log_rows.append({"run_utc": run_utc, "day": key[0], "subreddit": sub, "archive": archive,
                             "posts_fetched": len(ps), "posts_in_range": len(in_range),
                             "posts_with_ticker": len(with_t), "signals": "", "note": note})
            log.info("%s r/%s via %s: fetched=%d in_range=%d with_ticker=%d", day.date(), sub, archive,
                     len(ps), len(in_range), len(with_t))
            failures = failures + 1 if archive == "none" else 0
            if failures >= 6:  # archives are down or blocking us: stop instead of hammering them
                log.error("6 failed fetches in a row; stopping early. Rerun later to resume.")
                day = end
                break
            time.sleep(PAUSE)
        day += timedelta(days=1)
    save_cache(cache)
    E.append_rows(E.BACKFILL_LOG_CSV, E.BACKFILL_LOG_FIELDS, log_rows)
    posts = [p for p in cache.values() if base_start <= p.created_utc < end]

    hist: dict[str, list[datetime]] = {}
    for p in posts:
        for t in p.tickers:
            hist.setdefault(t, []).append(p.created_utc)

    clusters = [c for c in E.build_clusters(posts) if c.first >= start]
    comment_budget = max_comment_posts
    signals = []
    for c in clusters:
        c.baseline_per_hour = E.baseline_rate(hist.get(c.ticker, []), c.first)
        if len(c.posts) < E.MIN_POSTS:
            for p in c.posts:
                if comment_budget > 0 and p.score >= E.SINGLE_MIN_SCORE and p.num_comments >= E.SINGLE_MIN_COMMENTS:
                    try:
                        p.comment_texts = arctic_comments(p)
                    except Exception as e:
                        log.warning("comments %s: %s", p.id, e)
                    comment_budget -= 1
                    time.sleep(PAUSE)
        c.rule = E.qualifies(c)
        if not c.rule:
            continue
        f = E.cluster_features(c)
        f.update(signal_id=c.signal_id, origin="backfill", is_synthetic=0, model_prob="", alerted=0)
        signals.append(f)

    written = E.append_rows(E.SIGNALS_CSV, E.SIGNAL_FIELDS, signals, key="signal_id")
    total = sum(r["posts_fetched"] for r in log_rows)
    log.info("posts fetched=%d with_ticker=%d clusters=%d signals=%d new_rows=%d",
             total, len(posts), len(clusters), len(signals), written)
    return {"posts_fetched": total, "posts_with_ticker": len(posts), "clusters": len(clusters),
            "signals": len(signals), "new_signal_rows": written}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", default="wallstreetbets,stocks,StockMarket,investing,options,pennystocks,shortsqueeze")
    ap.add_argument("--start", help="YYYY-MM-DD (UTC)")
    ap.add_argument("--end", help="YYYY-MM-DD (UTC), exclusive; default 2 days ago")
    ap.add_argument("--days", type=int, default=30, help="used when --start is not given")
    ap.add_argument("--outcomes-only", action="store_true")
    ap.add_argument("--source", choices=["reddit", "stocktwits", "news"], default="reddit")
    ap.add_argument("--symbols", default="", help="stocktwits: comma list (default: built-in universe + trending)")
    ap.add_argument("--min-posts-fetched", type=int, default=1,
                    help="fail the run if fewer posts than this were fetched (stops silent zero runs)")
    a = ap.parse_args()

    if not a.outcomes_only:
        today = E.utc_now().replace(hour=0, minute=0, second=0, microsecond=0)
        end = E.to_utc(a.end) if a.end else today - timedelta(days=2)
        start = E.to_utc(a.start) if a.start else end - timedelta(days=a.days)
        subs = [s.strip() for s in a.subs.split(",") if s.strip()]
        if a.source == "news":
            res = backfill_news(a.days)
        elif a.source == "stocktwits":
            syms = [x.strip().upper() for x in a.symbols.split(",") if x.strip()] or ST_UNIVERSE
            try:
                tr = E.http_get("https://api.stocktwits.com/api/2/trending/symbols.json").json().get("symbols", [])
                syms = syms + [x["symbol"].upper() for x in tr if x.get("symbol")]
            except Exception as e:
                log.warning("trending: %s", e)
            res = backfill_stocktwits(syms, a.days)
        else:
            res = backfill(subs, start, end)
        if res["posts_fetched"] < a.min_posts_fetched and res["posts_with_ticker"] == 0:
            log.error("Only %d posts fetched - archives are not returning data. Failing the run.", res["posts_fetched"])
            return 2
    fill_outcomes()
    return 0


if __name__ == "__main__":
    sys.exit(main())
