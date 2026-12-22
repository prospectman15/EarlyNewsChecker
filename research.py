"""Temporary: long-term rules on SMALL companies. Fixed before any result was seen (2026-12-22):
- Small = market value $100M-$2B on the day (unadjusted price x share count as filed), price $3+,
  $0.5M-$20M traded a day, sales $20M+.
- Trading cost 0.6% each way; the winner is re-run at 1.0%.
- 32 versions, winner picked on 2017-2022 by neighbour-smoothed Sharpe, then run on 2023-2026.
  2023-2026 was already used once for large stocks, so a pass there is weaker evidence.
- PASS = beats SPY on return and Sharpe, and beats the average small stock, in BOTH periods.
"""
import itertools, json, multiprocessing, os, pickle, re, tempfile, zipfile, sys
from datetime import date, timedelta
import numpy as np, pandas as pd, requests
import engine as E, longterm as L

L.MIN_SALES, L.MIN_PRICE, L.MIN_DOLLAR_VOLUME, L.SLIPPAGE = 20e6, 1.0, 0.5e6, 0.006
CACHE = "cache/data.pkl"
DEV = (date(2017, 1, 3), date(2022, 12, 31)); HOLD = (date(2023, 1, 1), date(2026, 12, 18))

def norm(s):
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower().replace("&", " and "))
    s = re.sub(r"\b(class [a-z]|common stock|common shares?|ordinary shares?|american depositary.*|inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|the|new|de|md|nv|sa)\b", " ", s)
    return " ".join(s.split())

def universe():
    comp = L.companies()
    url = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
    k = E.alpaca_headers()
    dead = E.http_get("https://paper-api.alpaca.markets/v2/assets", params={"status": "inactive", "asset_class": "us_equity"}, headers=k).json()
    live = set(comp["ticker"])
    byname = {}
    for a in dead:
        if a.get("exchange") in ("NYSE", "NASDAQ") and re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", a["symbol"]) and a["symbol"] not in live and a.get("name"):
            byname.setdefault(norm(a["name"]), set()).add(a["symbol"])
    facts, gone = {}, {}
    with tempfile.TemporaryFile() as tmp:
        with requests.get(url, headers=L.SEC_UA, stream=True, timeout=120) as r:
            r.raise_for_status()
            for p in r.iter_content(1 << 20): tmp.write(p)
        with zipfile.ZipFile(tmp) as z:
            for name in z.namelist():
                m = re.fullmatch(r"CIK(\d{10})\.json", name)
                if not m: continue
                cik = int(m.group(1))
                if cik not in comp.index:
                    with z.open(name) as f: head = f.read(400).decode("utf8", "replace")
                    n = re.search(r'"entityName":"((?:[^"\\]|\\.)*)"', head)
                    syms = byname.get(norm(n.group(1))) if n else None
                    if not syms or len(syms) != 1: continue      # unmatched or ambiguous
                    gone[cik] = (next(iter(syms)), n.group(1))
                fx = L.compact(json.loads(z.read(name)))
                if any(t in fx for t in L.SALES): facts[cik] = fx
    gone = {c: v for c, v in gone.items() if c in facts}
    extra = pd.DataFrame({"ticker": [v[0] for v in gone.values()], "name": [v[1] for v in gone.values()]}, index=list(gone))
    extra = extra.drop_duplicates("ticker", keep=False)
    for c in set(gone) - set(extra.index): facts.pop(c)
    print(f"{len(comp)} listed now; {len(dead)} inactive assets; {len(extra)} departed companies matched", flush=True)
    return pd.concat([comp, extra]), facts

def load():
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    comp, facts = universe()
    sc = L.Scorer(comp, facts)
    px = L.Prices(list(sc.cik), date(2016, 1, 4), HOLD[1])
    os.makedirs("cache", exist_ok=True)
    pickle.dump((comp, facts, px), open(CACHE, "wb"), protocol=4)
    return comp, facts, px

def weekly_tables(sc, px, days):
    c = px.close.ffill(limit=5); mom = c.shift(21) / c.shift(252) - 1
    ends = [d for a, d in zip(days[1:], days) if a.isocalendar()[1] != d.isocalendar()[1]]
    pct = lambda s: s.rank(pct=True).fillna(0)
    out = {}
    for d in ends:
        s = sc.score(d, px)
        if s.empty: continue
        s["mom"] = mom.loc[d].reindex(s.index)
        cap = pd.to_numeric(s["raw_close"]) * pd.to_numeric(s["shares"])
        num = lambda k: pd.to_numeric(s[k], errors="coerce")
        fy = (num("fcf_ttm") / cap).where(cap > 0.05 * s["sales_ttm"])
        ok = cap.between(1e8, 2e9) & (pd.to_numeric(s["raw_close"]) >= 3) & (s["dollars"] <= 20e6)
        s["small"] = ok; pool = s; s = s[ok].copy(); fy = fy[ok]
        if s.empty: continue
        s["rank"] = s["score"] + s["rel6m"].rank(pct=True) * 0.999
        s["r_original"] = s["rank"]
        s["r_momentum"] = pct(s["mom"])
        s["r_growth_value"] = pct(num("sales_1y").clip(upper=0.6)) + pct(fy)
        s["r_quality"] = pct(num("fcf_ttm") / s["sales_ttm"]) + pct(num("profit_ttm") / s["sales_ttm"]) + pct(s["mom"])
        s["up"] = [x["uptrend"] for x in s["checks"]]; s["g"] = [x["sales_1y"] for x in s["checks"]]
        # Holdings that outgrow the size limits are still scored, so they can be kept; only small ones can be bought.
        rest = pool[~ok].copy(); rest["up"] = rest["g"] = False
        out[d] = pd.concat([s, rest]).drop(columns=["checks"])
    return out

def simulate(cfg, tabs, sc, px, start, end):
    rank, n, exit_rule, liq, crash = cfg
    spy_up = px.close['SPY'] > px.ma200['SPY']
    L.MAX_POSITIONS = n
    days = [d for d in px.close.index if start <= d <= end]
    pf, eq, cash, why = L.Portfolio(), {}, [], {}
    cap_ind, new_wk = max(4, n // 5), max(3, n // 4)
    for i, d in enumerate(days):
        if i: pf.step(d, days[i - 1], px.open, px.close)
        eq[d] = pf.total(); cash.append(pf.cash / eq[d])
        s = tabs.get(d)
        if s is None: continue
        busy = {o["ticker"] for o in pf.pending}; orders = []
        total = pf.total()
        risk_off = crash == "to_cash" and not spy_up[d]       # market below its 200-day average
        if risk_off: pf.pending = [o for o in pf.pending if o["side"] != "buy"]
        for t, p in pf.pos.items():
            if t in busy: continue
            if risk_off: orders.append({"ticker": t, "side": "sell", "why": "market"}); continue
            if t not in s.index: orders.append({"ticker": t, "side": "sell", "why": "gone"}); continue
            r = s.loc[t]; q = r["sales_q"]
            if r["score"] <= 5 or q is None or not q >= 0.05: orders.append({"ticker": t, "side": "sell", "why": "business"})
            elif exit_rule == "trend" and r["close"] < 0.95 * r["ma200"]: orders.append({"ticker": t, "side": "sell", "why": "trend"})
            elif p["value"] > (0.2 if n <= 12 else 0.1) * total:
                orders.append({"ticker": t, "side": "trim", "fraction": 1 - (0.12 if n <= 12 else 0.05) * total / p["value"], "why": "size"})
        out = {o["ticker"] for o in orders if o["side"] == "sell"}
        why.update({o['ticker']: o['why'] for o in orders if o['side'] == 'sell'})
        keep = [t for t in pf.pos if t not in out]; ind = [sc.sic(t) // 100 for t in keep]
        slots = min(new_wk, n - len(keep) - sum(o["side"] == "buy" for o in pf.pending))
        c = s[s["small"] & (s["score"] >= 9) & s["up"].astype(bool) & s["g"].astype(bool)].sort_values("r_" + rank, ascending=False)
        for t in c.index:
            if slots <= 0 or risk_off: break
            last = pf.sold.get(t)
            if t in pf.pos or t in busy or (last and why.get(t) != 'market' and (d - date.fromisoformat(last)).days < 56): continue
            k = sc.sic(t)
            if 6000 <= k < 6800 or ind.count(k // 100) >= cap_ind: continue
            orders.append({"ticker": t, "side": "buy", "why": rank}); ind.append(k // 100); slots -= 1
        pf.pending += orders
    pf.avg_cash = float(np.mean(cash))
    return pd.Series(eq), pf

def average_small(tabs, px, start, end):
    """Equal weight of every small stock that could be scored, refreshed weekly, no costs."""
    days = [d for d in px.close.index if start <= d <= end]; rets = px.close.pct_change(fill_method=None)
    v, m, eq = 1.0, [], {}
    for d in days:
        if len(m): v *= 1 + float(np.nan_to_num(rets.loc[d, m].clip(-0.95, 3).mean()))
        eq[d] = v
        if d in tabs: m = tabs[d].index[tabs[d]["small"].astype(bool)]
    return pd.Series(eq)

def show(name, eq, spy):
    p, b = L.performance(eq, spy), L.performance(spy)
    print(f"{name:42s} {p['per_year_pct']:6.1f}%/yr  drop {p['max_drawdown_pct']:6.1f}%  sharpe {p['sharpe']:.2f}  beta {p['beta']:.2f}  | SPY {b['per_year_pct']:.1f}% {b['sharpe']:.2f}", flush=True)
    return p

def dev(cfg):
    eq, pf = simulate(cfg, *CTX, *DEV)
    return eq, pf.avg_cash

def main():
    comp, facts, px = load()
    sc = L.Scorer(comp, facts); days = list(px.close.index)
    if os.path.exists("cache/sic.json"): sc.sic_cache = {int(k): v for k, v in json.load(open("cache/sic.json")).items()}
    tabs = weekly_tables(sc, px, [d for d in days if DEV[0] <= d <= HOLD[1]])
    print("weeks", len(tabs), "median scorable", np.median([len(t) for t in tabs.values()]), flush=True)
    span = lambda a: px.close["SPY"][(px.close.index >= a[0]) & (px.close.index <= a[1])]
    print("median small stocks a week", np.median([t["small"].sum() for t in tabs.values()]), flush=True)
    iwm = L.daily_bars(["IWM"], DEV[0], HOLD[1])["close"]["IWM"].dropna()
    avg = {}
    for nm, a in (("2017-2022", DEV), ("2023-2026", HOLD)):
        avg[nm] = average_small(tabs, px, *a)
        if nm == "2017-2022":
            show("average small stock " + nm, avg[nm], span(a)); show("IWM " + nm, iwm[(iwm.index >= a[0]) & (iwm.index <= a[1])], span(a))
    res = {}
    for t in sorted({t for s in tabs.values() for t in s.index[s["small"] & (s["score"] >= 9) & s["up"].astype(bool) & s["g"].astype(bool)]}): sc.sic(t)
    json.dump({int(k): v for k, v in sc.sic_cache.items()}, open("cache/sic.json", "w"))
    global CTX; CTX = (tabs, sc, px)
    cfgs = list(itertools.product(["original", "momentum", "growth_value", "quality"], [20, 40], ["trend", "business"], [0], ["stay", "to_cash"]))
    with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
        for cfg, (eq, cash) in zip(cfgs, pool.imap(dev, cfgs)):
            res[cfg] = show(f"{cfg} cash {cash:.0%}", eq, span(DEV))
    # Judge a variant with its neighbours (one setting changed), so a lone lucky cell can't win.
    sh = {c: r["sharpe"] for c, r in res.items()}
    smooth = {c: np.mean([sh[c]] + [sh[o] for o in sh if sum(a != b for a, b in zip(c, o)) == 1 and o[0] == c[0]]) for c in sh}
    best = max(smooth, key=smooth.get)
    print("\nCHOSEN on 2017-2022:", best, "smoothed sharpe", round(smooth[best], 2))
    base = ("original", 20, "trend", 0, "stay")
    print("\nHELD-OUT 2023-2026")
    show("average small stock", avg["2023-2026"], span(HOLD)); show("IWM", iwm[iwm.index >= HOLD[0]], span(HOLD))
    for name, cfg, slip in (("chosen", best, .006), ("chosen, 1.0% cost", best, .01), ("original rules", base, .006)):
        L.SLIPPAGE = slip
        eq, pf = simulate(cfg, tabs, sc, px, *HOLD); show(name, eq, span(HOLD))
        y = eq.groupby([d.year for d in eq.index]).agg(["first", "last"]); print("   by year", {int(k): round((r["last"] / r["first"] - 1) * 100, 1) for k, r in y.iterrows()})
        sells = [t for t in pf.trades if t["side"] == "sell"]; print("   cash", f"{pf.avg_cash:.0%}", "sells", len(sells), "win%", round(100 * np.mean([t["gain_pct"] > 0 for t in sells]) if sells else 0))

    L.SLIPPAGE = .01; eq, _ = simulate(best, tabs, sc, px, *DEV); show("chosen, 1.0% cost, 2017-2022", eq, span(DEV))

if __name__ == "__main__":
    main()
