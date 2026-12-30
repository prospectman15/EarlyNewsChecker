"""Replay the live entry rules on two years of news (see PLAN.md). Writes derived
numbers only (R units and percentages), never raw market data."""
import argparse, bisect, logging, os, sys, time
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd, requests
import engine as E, timing as T

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("replay")
H, S, GAP, _last = E.alpaca_headers(), requests.Session(), 0.35, [0.0]
MIN = pd.Timedelta(minutes=1)


def get(path, params):
    for i in range(7):
        w = _last[0] + GAP - time.monotonic()
        if w > 0:
            time.sleep(w)
        _last[0] = time.monotonic()
        try:
            r = S.get(E.ALPACA_DATA + path, params=params, headers=H, timeout=60)
            if r.status_code == 200:
                return r.json()
            msg = f"HTTP {r.status_code} {r.text[:150]}"
            if r.status_code == 400 and "invalid symbol" in r.text:
                raise ValueError(r.text)
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(msg)
        except requests.RequestException as e:
            msg = type(e).__name__
        time.sleep(min(60, 4 * 2 ** i))
    raise RuntimeError(f"{path}: {msg}")


def bars(symbols, start, end, tf, feed="sip", adj="split", chunk=200):
    raw, syms = {}, sorted(set(symbols))
    i = 0
    while i < len(syms):
        part = syms[i:i + chunk]
        p = dict(symbols=",".join(part), timeframe=tf, start=E.iso(start), end=E.iso(end), limit=10000,
                 adjustment=adj, feed=feed)
        got = {}
        try:
            while True:
                js = get("/v2/stocks/bars", p)
                for t, rows in (js.get("bars") or {}).items():
                    got.setdefault(t, []).extend(rows)
                if not js.get("next_page_token"):
                    break
                p["page_token"] = js["next_page_token"]
        except ValueError as e:  # one bad symbol fails the whole batch: drop it, retry
            bad = [t for t in part if f": {t}\"" in str(e) or str(e).rstrip('"}\n ').endswith(" " + t)]
            if not bad:
                raise
            syms = [t for t in syms if t not in bad]
            continue
        raw.update(got)
        i += chunk
    out = {}
    for t, rows in raw.items():
        d = pd.DataFrame(rows)
        d.index = pd.to_datetime(d["t"], utc=True)
        d = d.rename(columns=dict(o="Open", h="High", l="Low", c="Close", v="Volume"))[["Open", "High", "Low", "Close", "Volume"]]
        d = d[~d.index.duplicated(keep="last")].sort_index()
        if not tf.endswith("Day"):
            et = d.index.tz_convert(E.ET)
            m = et.hour * 60 + et.minute
            d = d[(m >= 570) & (m < 960)]
        if len(d):
            out[t] = d
    return out


def news(start, end):
    out, p = [], dict(start=E.iso(start), end=E.iso(end), limit=50, sort="asc", include_content="false")
    while True:
        js = get("/v1beta1/news", p)
        out += js.get("news", [])
        if not js.get("next_page_token"):
            return out
        p["page_token"] = js["next_page_token"]


_slow_indicators = T.indicators


def fast_indicators(b):
    """Same numbers as timing.indicators, with the volume baseline only for the last session (all that is used)."""
    b = b.copy()
    b["ema9"] = b["Close"].ewm(span=9, adjust=False).mean()
    h, l, pv = b["High"].values, b["Low"].values, b["Close"].shift().values
    tr = np.fmax(h - l, np.fmax(np.abs(h - pv), np.abs(l - pv)))
    b["atr14"] = pd.Series(tr, index=b.index).rolling(14, min_periods=5).mean()
    ns = b.index.as_unit("s").asi8 if hasattr(b.index, "as_unit") else b.index.asi8 // 10**9
    et = b.index.tz_convert(E.ET)
    tod, vol = (et.hour * 60 + et.minute).values, b["Volume"].values.astype(float)
    base = np.full(len(b), np.nan)
    for i in np.where(ns >= ns[-1] - 9 * 3600)[0]:
        same = vol[:i][tod[:i] == tod[i]][-5:]
        if len(same) >= 2:
            base[i] = np.median(same)
        elif i >= 10:
            base[i] = np.median(vol[max(0, i - 60):i])
    b["vol_base"] = base
    return b


T.indicators = fast_indicators


def quick(day, start, prev_close):
    """Cheap necessary condition for an entry: a 1.5% move from the reference in the first 3 bars."""
    ts = pd.Timestamp(start)
    pre = day[day.index + T.BAR <= ts]
    ref = float(pre["Close"].iloc[-1]) if len(pre) else prev_close
    a = day[day.index + T.BAR > ts].iloc[:3]
    if not len(a) or not ref:
        return False
    return max(a["High"].max() / ref - 1, 1 - a["Low"].min() / ref) >= (0.0149 if len(pre) else 0.008)


def features(s, side, start, posts, d5, daily, m1, spy, day, ps, sess_open):
    """Only facts known when the entry is detected (te + 7 minutes)."""
    te = pd.Timestamp(s.entry_time)
    det = te + 7 * MIN
    f = {}
    today = m1[m1.index < det]
    px = float(today["Close"].iloc[-1])
    hist = daily[daily.index.date < day]
    c = hist["Close"]
    pc = float(c.iloc[-1]) if len(c) else np.nan
    f["risk_pct"] = abs(s.entry_price - s.stop) / s.entry_price * 100
    f["rvol"], f["impulse_pct"] = s.rvol or 0, s.impulse_pct or 0
    f["atr5_pct"] = (s.atr or np.nan) / s.entry_price * 100
    f["min_since_open"] = (te - pd.Timestamp(sess_open)).total_seconds() / 60
    f["gap_side"] = side * (float(m1["Open"].iloc[0]) / pc - 1) * 100
    f["day_ret_side"] = side * (px / pc - 1) * 100
    f["ret5d_side"] = side * (pc / float(c.iloc[-6]) - 1) * 100 if len(c) > 6 else np.nan
    f["ret20d_side"] = side * (pc / float(c.iloc[-21]) - 1) * 100 if len(c) > 21 else np.nan
    rng = ((hist["High"] - hist["Low"]) / hist["Close"]).iloc[-20:]
    f["range20_pct"] = float(rng.mean()) * 100 if len(rng) else np.nan
    f["log_dollar_vol20"] = float(np.log10((hist["Close"] * hist["Volume"]).iloc[-20:].mean() + 1)) if len(hist) else np.nan
    f["log_dollar_vol_today"] = float(np.log10((today["Close"] * today["Volume"]).sum() + 1))
    v = today["Volume"].sum()
    vwap = float((today["Close"] * today["Volume"]).sum() / v) if v else px
    f["vs_vwap_side"] = side * (px / vwap - 1) * 100
    hi, lo = today["High"].max(), today["Low"].min()
    pos = (px - lo) / (hi - lo) if hi > lo else 0.5
    f["range_pos_side"] = pos if side > 0 else 1 - pos
    f["late_r"] = side * (px - s.entry_price) / abs(s.entry_price - s.stop)
    sp = spy[spy.index < det]
    so, sl, spc = float(spy["Open"].iloc[0]), float(sp["Close"].iloc[-1]), ps
    f["spy_open_side"] = side * (sl / so - 1) * 100
    f["spy_day_side"] = side * (sl / spc - 1) * 100
    f["spy_30m_side"] = side * (sl / float(sp["Close"].iloc[-31] if len(sp) > 31 else so) - 1) * 100
    f["side"] = side
    txt = [f"{p['headline'] or ''} {p.get('summary') or ''}" for p in posts]
    f["n_posts"] = len(txt)
    f["sent_side"] = side * float(np.mean([E.sentiment(x) for x in txt]))
    f["news_age_min"] = (te - pd.Timestamp(posts[0]["_t"])).total_seconds() / 60
    f["overnight"] = int(pd.Timestamp(posts[0]["_t"]) < pd.Timestamp(sess_open))
    for k in E.CATALYSTS:
        f[k] = max(E.catalysts(x).get(k, 0) for x in txt)
    return f


def direction_row(t, day, day_bars, daily, spy5, op, cl, st, known, pc):
    """One row per stock and day: what was known at a price you could have traded at (first 5-minute
    bar starting 2+ minutes after the news, 9:35 for overnight news), and what happened next."""
    b = day_bars[day_bars.index < pd.Timestamp(cl)]
    a = b[b.index >= pd.Timestamp(st) + 2 * MIN]
    end = pd.Timestamp(cl) - T.BAR
    if len(a) < 3 or a.index[0] >= end - pd.Timedelta(minutes=30):
        return None
    t0, px = a.index[0], float(a["Open"].iloc[0])
    pre = b[b.index + T.BAR <= pd.Timestamp(st)]
    ref = float(pre["Close"].iloc[-1]) if len(pre) else pc
    before = b[b.index < t0]
    hist = daily[t][daily[t].index.date < day]
    nxt = daily[t][daily[t].index.date > day]
    sh, sn = daily["SPY"][daily["SPY"].index.date < day], daily["SPY"][daily["SPY"].index.date > day]
    sb = spy5[spy5.index >= t0]
    if not len(sb) or len(hist) < 6:
        return None
    s0 = float(sb["Open"].iloc[0])
    upto = lambda d, e: float(d[d.index + T.BAR <= e]["Close"].iloc[-1])
    h1 = min(t0 + pd.Timedelta(minutes=60), end)
    c = hist["Close"]
    dv = (hist["Close"] * hist["Volume"]).iloc[-20:].mean()
    f = dict(day=str(day), ticker=t, entry_utc=E.iso(t0), overnight=int(known[0]["_t"] < op),
             react=(px / ref - 1) * 100, day_ret=(px / pc - 1) * 100,
             react_vol=float(np.log10(((before["Close"] * before["Volume"]).sum() + 1) / (dv + 1))),
             last_bar=(float(before["Close"].iloc[-1] / before["Open"].iloc[-1]) - 1) * 100 if len(before) else 0.0,
             ret5d=(pc / float(c.iloc[-6]) - 1) * 100, ret20d=(pc / float(c.iloc[-21]) - 1) * 100 if len(c) > 20 else np.nan,
             range20=float(((hist["High"] - hist["Low"]) / c).iloc[-20:].mean()) * 100, log_dv=float(np.log10(dv + 1)),
             spy_day=(s0 / float(sh["Close"].iloc[-1]) - 1) * 100,
             min_since_open=(t0 - pd.Timestamp(op)).total_seconds() / 60, n_posts=len(known),
             sent=float(np.mean([E.sentiment(f"{p.get('headline') or ''} {p.get('summary') or ''}") for p in known])),
             ret_60m=(upto(a, h1) / px - 1) * 100, spy_60m=(upto(sb, h1) / s0 - 1) * 100,
             ret_eod=(upto(a, end) / px - 1) * 100, spy_eod=(upto(sb, end) / s0 - 1) * 100,
             ret_next=(float(nxt["Close"].iloc[0]) / px - 1) * 100 if len(nxt) else np.nan,
             spy_next=(float(sn["Close"].iloc[0]) / s0 - 1) * 100 if len(sn) else np.nan)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in f.items()}


def clean_text(t, known, names):
    """Lower-case words of headline + summary, without the company's own name or ticker."""
    x = " ".join(f"{p.get('headline') or ''} {p.get('summary') or ''}" for p in known)
    x = E.re.sub(r"<[^>]+>|&\w+;|https?://\S+", " ", x)
    x = E.re.sub(rf"\b{E.re.escape(t)}\b", " ", x)
    x = " " + E._norm_text(x) + " "
    for k in sorted(names.get(t) or [], key=len, reverse=True):
        x = x.replace(f" {k} ", " ")
    return E.re.sub(r"\d+", "0", x)[:3000]


def save_direction(rows, texts, out):
    """Word counts only (single words and pairs seen 30+ times), not the articles."""
    import json, scipy.sparse as sp
    from sklearn.feature_extraction.text import CountVectorizer
    pd.DataFrame(rows).to_csv(f"{out}/direction.csv.gz", index=False)
    v = CountVectorizer(ngram_range=(1, 2), min_df=min(30, max(1, len(texts) // 20)), max_features=40000, binary=True, token_pattern=r"[a-z0]{2,}")
    X = v.fit_transform(texts)
    sp.save_npz(f"{out}/words.npz", X.astype(np.int8))
    json.dump(list(v.get_feature_names_out()), open(f"{out}/vocab.json", "w"))


def path(s, side, m1, close):
    """Minute by minute (then 5-minute) after the entry bar opens, in R from the trigger, favourable = +."""
    te, risk = pd.Timestamp(s.entry_time), abs(s.entry_price - s.stop)
    a = m1[(m1.index >= te) & (m1.index < pd.Timestamp(close))]
    mins = ((a.index - te).total_seconds() // 60).astype(int)
    g = np.where(mins < 90, mins, mins // 5 * 5)
    hi, lo = (a["High"], a["Low"]) if side > 0 else (a["Low"], a["High"])
    d = pd.DataFrame({"m": g, "o": a["Open"].values, "fav": hi.values, "adv": lo.values, "c": a["Close"].values})
    for k in ("o", "fav", "adv", "c"):
        d[k] = side * (d[k] - s.entry_price) / risk
    d = d.groupby("m").agg(o=("o", "first"), fav=("fav", "max"), adv=("adv", "min"), c=("c", "last")).reset_index()
    return d.round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-02"); ap.add_argument("--end", default="2026-12-29")
    ap.add_argument("--out", default="research/out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = E.ticker_names()
    t0, t1 = pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end, tz="UTC") + pd.Timedelta(hours=23)
    sess = pd.concat([E._schedule(y) for y in range(t0.year, t1.year + 1)])
    sess = sess[(sess["market_open"] >= t0) & (sess["market_open"] <= t1)]
    try:
        r = S.get("https://paper-api.alpaca.markets/v2/assets", params={"asset_class": "us_equity"}, headers=H, timeout=120)
        assets = {x["symbol"]: x for x in r.json()}
    except Exception as e:
        log.info("assets: %s", e); assets = {}
    log.info("sessions=%d assets=%d", len(sess), len(assets))
    began, setups, paths, funnel, drows, dtext = time.time(), [], [], [], [], []
    for month, ms in sess.groupby(sess["market_open"].dt.strftime("%Y-%m")):
        o0, c1 = ms["market_open"].iloc[0], ms["market_close"].iloc[-1]
        items = []
        d = o0 - pd.Timedelta(hours=18)
        while d < c1:
            items += news(d.to_pydatetime(), min(d + pd.Timedelta(days=1), c1).to_pydatetime())
            d += pd.Timedelta(days=1)
        items = list({n["id"]: n for n in items}.values())
        posts = {}
        for n in items:
            syms = n.get("symbols") or []
            if not 1 <= len(syms) <= 2:
                continue
            n["_t"] = E.to_utc(n["created_at"])
            txt = f"{n.get('headline') or ''} {n.get('summary') or ''}"
            for t in syms:
                if E.re.fullmatch(r"[A-Z]{1,5}(\.[AB])?", t) and t not in E.EXCLUDE and E.news_is_about(t, txt, names):
                    posts.setdefault(t, []).append(n)
        for v in posts.values():
            v.sort(key=lambda n: n["_t"])
        ds, de = o0.to_pydatetime() - timedelta(days=50), min(c1.to_pydatetime() + timedelta(days=8), E.utc_now() - timedelta(minutes=30))
        daily = bars(list(posts) + ["SPY"], ds, de, "1Day")
        raw = bars(list(posts), ds, de, "1Day", adj="raw")
        for _, row in ms.iterrows():
            op, cl = row["market_open"].to_pydatetime(), row["market_close"].to_pydatetime()
            day = pd.Timestamp(op).tz_convert(E.ET).date()
            cand, fn = {}, dict(day=str(day), news_tickers=0, priced=0)
            for t, ps in posts.items():
                w = [p for p in ps if op - timedelta(hours=18) <= p["_t"] < cl]
                if not w:
                    continue
                fn["news_tickers"] += 1
                if t not in daily or t not in raw:
                    continue
                r0, d0 = raw[t][raw[t].index.date < day], daily[t][daily[t].index.date < day]
                if not len(r0) or not len(d0) or r0["Close"].iloc[-1] < 3.5:
                    continue
                st = max(op, w[0]["_t"])
                known = [p for p in w if p["_t"] <= st]
                cand[t] = (st, known, float(d0["Close"].iloc[-1]), float(r0["Close"].iloc[-1]) / float(d0["Close"].iloc[-1]))
            fn["priced"] = len(cand)
            found = []
            for feed in ("iex", "sip"):
                today = bars(list(cand) + ["SPY"], op, cl, "5Min", feed)
                spy5 = today.pop("SPY", None)
                if feed == "sip" and spy5 is not None:
                    for t, b in today.items():
                        st, known, pc, scale = cand[t]
                        x = direction_row(t, day, b, daily, spy5, op, cl, st, known, pc) if pc * scale >= 5 else None
                        if x:
                            x.update(named=int(bool(names.get(t))), log_price=round(float(np.log10(pc * scale)), 3),
                                     etb=int(bool(assets.get(t, {}).get("shortable") and assets.get(t, {}).get("easy_to_borrow"))))
                            drows.append(x); dtext.append(clean_text(t, known, names))
                q = [t for t in today if quick(today[t], cand[t][0], cand[t][2])]
                fn[f"moved_{feed}"] = len(q)
                full = bars(q, op - timedelta(days=12), cl, "5Min", feed) if q else {}
                k = 0
                for t, b in full.items():
                    st, known, pc, scale = cand[t]
                    prior = b[b.index + T.BAR <= pd.Timestamp(st)]
                    if prior.empty:
                        continue
                    s, side = T.evaluate_either(b[b.index + T.BAR <= pd.Timestamp(st) + pd.Timedelta(minutes=60)],
                                                st, float(prior["Close"].iloc[-1]))
                    if s.stage == "entry" and side and s.entry_price * scale >= 5 and s.entry_price != s.stop:
                        found.append((feed, t, s, side)); k += 1
                fn[f"entries_{feed}"] = k
            if found:
                m1 = bars([t for _, t, _, _ in found] + ["SPY"], op, cl, "1Min")
                spy = m1.get("SPY")
                spd = daily["SPY"][daily["SPY"].index.date < day]["Close"].iloc[-1]
                for feed, t, s, side in found:
                    b = m1.get(t)
                    if b is None or not (b.index < pd.Timestamp(s.entry_time) + 7 * MIN).any():
                        continue
                    st, known, pc, scale = cand[t]
                    sid = f"{feed}-{day}-{t}"
                    x = assets.get(t, {})
                    f = features(s, side, st, known, None, daily[t], b, spy, day, float(spd), op)
                    f["log_price"] = float(np.log10(s.entry_price * scale))
                    setups.append(dict(id=sid, feed=feed, day=str(day), ticker=t, entry_utc=E.iso(s.entry_time),
                                       mins_to_close=int((cl - s.entry_time).total_seconds() // 60),
                                       etb=int(bool(x.get("shortable") and x.get("easy_to_borrow"))),
                                       listed=int(x.get("status") == "active" and bool(x.get("tradable"))),
                                       headline=(known[0].get("headline") or "")[:120].replace("\n", " "),
                                       **{k: round(float(v), 4) for k, v in f.items()}))
                    paths.append(path(s, side, b, cl).assign(id=sid))
            funnel.append(fn)
            log.info('%s', fn)
        pd.DataFrame(funnel).to_csv(f"{a.out}/funnel.csv", index=False)
        if setups:
            pd.DataFrame(setups).to_csv(f"{a.out}/setups.csv", index=False)
            pd.concat(paths).to_csv(f"{a.out}/paths.csv.gz", index=False)
        if drows:
            pd.DataFrame(drows).to_csv(f"{a.out}/direction.csv.gz", index=False)
        log.info("%s done: %d news, %d setups so far, %.0f min", month, len(items), len(setups), (time.time() - began) / 60)

    if drows:
        save_direction(drows, dtext, a.out)


if __name__ == "__main__":
    main()
