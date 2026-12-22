"""Collects creator picks (step: picks) and their prices and company data (step: prices) for creators/PLAN.md."""
import hashlib, io, json, os, re, sys, tempfile, time, zipfile
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine as E

HERE = os.path.dirname(os.path.abspath(__file__))
PICKS, OUT = f"{HERE}/picks.csv.gz", f"{HERE}/priced.csv.gz"
HOLDS = [5, 20, 60, 120, 250]
SYM = r"[A-Z]{1,5}(\.[A-Z])?"
RENAMED = {"FB": "META", "META": "FB", "SQ": "XYZ", "XYZ": "SQ", "TWTR": "TWTR"}
TODAY = date.today()
FLAIRS = [("wallstreetbets", "DD"), ("stocks", "Company Analysis"), ("ValueInvesting", "Stock Analysis"),
          ("smallstreetbets", "Epic DD Analysis"), ("pennystocks", "DD"), ("StockMarket", "Fundamentals/DD")]
BEAR = re.compile(r"\b(puts?|short(?:ing)?|bearish|overvalued|sell|selling|crash|bubble|fraud|scam|avoid|dump|bagholders?|bankrupt\w*)\b", re.I)
SQUEEZE = re.compile(r"\b(short (?:squeeze|interest|float|sellers?|ladder)|shorts)\b", re.I)


def entry_ref(ts):
    """Date whose NEXT session is the first one opening after the post."""
    t = ts.astimezone(ZoneInfo("America/New_York"))
    return t.date() - timedelta(days=1) if (t.hour, t.minute) < (9, 25) else t.date()


def symbols():
    """Every US symbol Alpaca knows, departed companies included, so vanished stocks are not dropped."""
    out = {}
    for st in ("inactive", "active"):
        for a in E.http_get("https://paper-api.alpaca.markets/v2/assets", params={"status": st, "asset_class": "us_equity"},
                            headers=E.alpaca_headers(), timeout=120).json():
            if re.fullmatch(SYM, a["symbol"]) and not re.search(r"\b(ETF|ETN|Fund|Warrants?|Trust Units)\b", a.get("name") or ""):
                out[a["symbol"]] = a.get("name")
    return set(out)


def youtube():
    api = "https://huggingface.co/api/datasets/gtfintechlab/VideoConviction/tree/main?recursive=1"
    files = [f["path"] for f in E.http_get(api).json()]
    print("dataset files", files, flush=True)
    frames = []
    for f in files:
        if f.endswith((".csv", ".parquet")):
            b = io.BytesIO(E.http_get(f"https://huggingface.co/datasets/gtfintechlab/VideoConviction/resolve/main/{f}", timeout=180).content)
            d = pd.read_csv(b) if f.endswith("csv") else pd.read_parquet(b)
            print(f, d.shape, list(d.columns), flush=True)
            if {"action", "ticker_name", "publishedAt"} <= set(d.columns):
                frames.append(d)
    d = pd.concat(frames).drop_duplicates(["video_id", "start", "ticker_name", "action"])
    print("rows", len(d), "actions", d.action.value_counts(dropna=False).to_dict(), "videos", d.video_id.nunique(), "channels", d.channelTitle.nunique(), flush=True)
    d = d[d.action.eq("Buy") & d.ticker_name.notna()]
    fix = {"APPL": "AAPL", "GOOGL": "GOOG", "GLDLF": "GLDG", "HLIX": "HLX", "SKWS": "SWKS", "PVDA": "NVDA", "PLTO": "PLTR"}
    d["ticker"] = d.ticker_name.str.upper().str.split(":").str[-1].str.replace(r"[^A-Z. ]", "", regex=True).str.strip().str.split(" ").str[-1].replace(fix)
    ts = pd.to_datetime(d.publishedAt, utc=True)
    return pd.DataFrame({"source": "youtube", "posted": ts.dt.strftime("%Y-%m-%dT%H:%MZ"), "filed": [entry_ref(t) for t in ts], "ticker": d.ticker,
                         "who": d.channelTitle, "strength": d.conviction_score, "sub": "youtube", "key": d.video_id})


def reddit(valid):
    rows, shown = [], 0
    for sub, flair in FLAIRS:
        after, end, n, kept = int(datetime(2019, 1, 1, tzinfo=timezone.utc).timestamp()), int(time.time()), 0, 0
        while True:
            try:
                got = E.http_get("https://arctic-shift.photon-reddit.com/api/posts/search", params={"subreddit": sub, "link_flair_text": flair,
                                 "after": after, "before": end, "limit": 100, "sort": "asc"}, tries=6, timeout=90).json().get("data") or []
            except RuntimeError as e:
                print("STOPPED", sub, flair, datetime.fromtimestamp(after, timezone.utc), str(e)[:200], flush=True)
                break
            n += len(got)
            for p in got:
                title, body = p.get("title") or "", p.get("selftext") or ""
                rest = SQUEEZE.sub(" ", title)
                t = E.extract_tickers(title, valid)
                if len(t) != 1:
                    found = [x for x in E.extract_tickers(body, valid) if not t or x in t]
                    count = {x: len(re.findall(rf"(?<![A-Za-z]){re.escape(x)}(?![A-Za-z])", title + " " + body)) for x in found}
                    top = sorted(count, key=count.get, reverse=True)[:2]
                    if not top or count[top[0]] < 3 or (len(top) > 1 and count[top[0]] < 2 * count[top[1]]):
                        continue            # a list or a market comment, not one pitch
                    t = top[:1]
                if BEAR.search(rest) or len(re.findall(r"\b(puts|bearish|overvalued)\b", body, re.I)) > len(re.findall(r"\b(calls|bullish|undervalued|upside)\b", body, re.I)):
                    continue
                kept += 1
                ts = datetime.fromtimestamp(int(float(p["created_utc"])), timezone.utc)
                if kept % 150 == 1:
                    print("  sample", ts.date(), t[0], "|", title[:90], flush=True)
                rows.append(dict(source="reddit", posted=ts.strftime("%Y-%m-%dT%H:%MZ"), filed=entry_ref(ts), ticker=t[0], strength=len(body), sub=sub,
                                 who=hashlib.sha256(("creators" + str(p.get("author"))).encode()).hexdigest()[:10] if p.get("author") not in (None, "[deleted]") else "", key=p["id"]))
            if len(got) < 100:
                break
            nxt = int(float(got[-1]["created_utc"]))
            after = nxt if nxt > after else after + 1
            time.sleep(1)
        print(sub, flair, "posts", n, "pitches kept", kept, flush=True)
    return pd.DataFrame(rows)


def picks():
    y = youtube()
    r = reddit(symbols())
    d = pd.concat([y, r]).drop_duplicates(["source", "key", "ticker"])
    d = d[d.ticker.fillna("").str.fullmatch(SYM)]
    d.sort_values("posted").to_csv(PICKS, index=False)
    print(d.groupby(["source", d.posted.str[:4]]).size().to_string())


# ------------------------------------------------------------------ prices and company data
def bars(symbols, start, end, adj, asof):
    parts, stack = [], [sorted(symbols)[i:i + 100] for i in range(0, len(symbols), 100)]
    while stack:
        part, token, got = stack.pop(), None, []
        try:
            while True:
                p = {"symbols": ",".join(part), "timeframe": "1Day", "start": str(start), "end": str(end), "limit": 10000, "adjustment": adj, "feed": "sip", "asof": str(asof)}
                if token:
                    p["page_token"] = token
                js = E.http_get(f"{E.ALPACA_DATA}/v2/stocks/bars", params=p, headers=E.alpaca_headers(), tries=6).json()
                time.sleep(0.5)             # the live scanner shares the 200-a-minute limit
                for s, r in (js.get("bars") or {}).items():
                    got.append(pd.DataFrame({"t": [x["t"][:10] for x in r], "s": s, "o": [x["o"] for x in r], "c": [x["c"] for x in r], "v": [x["v"] for x in r]}))
                token = js.get("next_page_token")
                if not token:
                    break
        except RuntimeError as e:
            if "invalid symbol" not in str(e):
                raise
            if len(part) > 1:
                stack += [part[:len(part) // 2], part[len(part) // 2:]]
            continue
        parts += got
    df = pd.concat(parts)
    df["t"] = pd.to_datetime(df.t)
    df = df.drop_duplicates(["t", "s"], keep="last").set_index(["t", "s"])
    return {k: df[k].unstack().sort_index() for k in "ocv"}


def price(ev):
    done, last = [], TODAY - timedelta(days=3)
    ev["q"] = ev.filed.dt.to_period("Q")
    for q, e in ev.groupby("q"):
        a, z = q.start_time.date(), q.end_time.date()
        syms = set(e.ticker) | {RENAMED[t] for t in e.ticker if t in RENAMED} | {"SPY", "IWM", "QQQ"}
        adj = bars(syms, a - timedelta(days=130), min(z + timedelta(days=385), last), "all", min(z, last))
        raw = bars(syms, a - timedelta(days=75), min(z + timedelta(days=6), last), "raw", min(z, last))
        days = adj["c"].SPY.dropna().index
        O, C = adj["o"].reindex(days), adj["c"].reindex(days)
        rd = raw["c"].SPY.dropna().index
        rc, rv = raw["c"].reindex(rd), raw["v"].reindex(rd)
        dv = (rc * rv).fillna(0).rolling(20, min_periods=10).median()
        rows = []
        for r in e.itertuples():
            x = {}
            i, k = days.searchsorted(r.filed, side="right"), rd.searchsorted(r.filed, side="right") - 1
            has = lambda s: s in C and s in rc and i < len(days) and i > 0 and not np.isnan(O[s].iloc[i]) and k >= 0
            t = r.ticker if has(r.ticker) else RENAMED.get(r.ticker, r.ticker)
            if has(t):
                c, o = C[t].to_numpy(), O[t].to_numpy()
                live = np.flatnonzero(~np.isnan(c))
                x.update(px=rc[t].iloc[k], dv=dv[t].iloc[k], entry_day=days[i].date(), gap=o[i] / c[i - 1] - 1)
                for b in (5, 20, 60):
                    if i > b:
                        x[f"prior{b}"] = c[i - 1] / c[i - 1 - b] - 1
                for h in HOLDS:
                    n = i + h - 1
                    if n < len(days):
                        m = live[live <= n][-1] if (live <= n).any() and live[live <= n][-1] >= i else i
                        x[f"r{h}"], x[f"dead{h}"] = (c[m] if not np.isnan(c[m]) else o[i]) / o[i] - 1, int(n - m > 5)
                        for b in ("SPY", "IWM", "QQQ"):
                            x[f"{b.lower()}{h}"] = C[b].iloc[n] / O[b].iloc[i] - 1
            rows.append(x)
        done.append(pd.concat([e.drop(columns="q").reset_index(drop=True), pd.DataFrame(rows)], axis=1))
        print(q, len(e), "picks, priced", int(done[-1].px.notna().sum()) if "px" in done[-1] else 0, flush=True)
    return pd.concat(done, ignore_index=True)


def company(d):
    """Adds sales growth and profit as public on each pick's date. longterm.py and research.py come from the long-term branch."""
    import longterm as L, research as R
    L.MIN_SALES = 50e6
    comp, facts = R.universe()
    cik = {t: c for c, t in comp.ticker.items() if c in facts}
    out = []
    for t, f in zip(d.ticker, d.filed):
        c = cik.get(t) or cik.get(RENAMED.get(t, ""))
        x = L.fundamentals(facts[c], f.toordinal()) if c else None
        out.append(dict(has_cik=int(c is not None), sales_q=x and x["sales_q"], profit=x and x["profit_ttm"], ocf=x and x["ocf_ttm"]))
    return pd.concat([d, pd.DataFrame(out)], axis=1)


def main():
    if sys.argv[1] == "picks":
        return picks()
    d = price(pd.read_csv(PICKS, parse_dates=["filed"], dtype={"who": str}))
    d.round(5).to_csv(OUT, index=False)
    d = company(d)
    d.round(5).to_csv(OUT, index=False)
    print("company data for", d.sales_q.notna().sum(), "of", d.px.notna().sum(), "priced")


if __name__ == "__main__":
    main()
