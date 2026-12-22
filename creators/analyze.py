"""Scores creators/PLAN.md. python creators/analyze.py"""
import os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
HOLDS = [5, 20, 60, 120, 250]
d = pd.read_csv(f"{HERE}/priced.csv.gz", parse_dates=["filed", "entry_day"], dtype={"who": str}).sort_values("posted").reset_index(drop=True)
print("picks", d.groupby("source").size().to_dict(), "priced", d[d.px.notna()].groupby("source").size().to_dict())
d["slip"] = np.select([d.dv >= 50e6, d.dv >= 10e6, d.dv >= 2e6], [.0005, .0015, .004], .01)
for h in HOLDS:
    d[f"net{h}"] = d[f"r{h}"] - 2 * d.slip
    d[f"x{h}"] = d[f"net{h}"] - d[f"spy{h}"]
d = d[(d.px >= 2) & (d.dv >= 5e5)].copy()
print("tradable", d.groupby("source").size().to_dict())

d["done60"] = d.entry_day + pd.offsets.BDay(65)          # result certainly known by then
good = pd.Series(False, index=d.index)
for _, g in d[d.who.fillna("").ne("")].groupby(["source", "who"]):
    for i in g.index:
        past = g.loc[(g.done60 < g.filed[i]) & g.x60.notna(), "x60"]
        good[i] = len(past) >= 3 and past.mean() > 0

argued = np.where(d.source.eq("youtube"), d.strength >= 2, d.strength >= 1500)
calm = (d.prior5 <= .05) & (d.prior20 <= .10) & (d.gap <= .03)
ran = (d.prior5 > .05) | (d.prior20 > .10) | (d.gap > .03)
solid = (d.sales_q >= .10) & ((d.profit > 0) | (d.ocf > 0))
R = {"1 all": argued | True, "2 argued": argued, "3 not run up": calm, "4 already ran": ran, "5 solid company": solid,
     "6 CHASE": argued & calm & solid, "7 good record": good}
P = {"R19-22": d.source.eq("reddit") & (d.filed < "2023"), "R23-26": d.source.eq("reddit") & (d.filed >= "2023"), "YT": d.source.eq("youtube")}


def nw(x, m, h):
    """t-stat of monthly averages, allowing for overlapping holds (Newey-West)."""
    s = x.groupby(m).mean(); n = len(s)
    if n < 12: return np.nan
    e = s - s.mean(); L = h // 21 + 1
    v = (e @ e) / n + 2 * sum((1 - l / (L + 1)) * (e.values[l:] @ e.values[:-l]) / n for l in range(1, min(L, n - 1) + 1))
    return s.mean() / np.sqrt(v / n) if v > 0 else np.nan


rows = []
for name, mask in R.items():
    g = d[mask]; keep = []
    for _, p in g.groupby(["source", "ticker"]):         # one pick per stock per 30 days
        last = None
        for i, f in zip(p.index, p.filed):
            if last is None or (f - last).days >= 30: keep.append(i); last = f
    g = g.loc[sorted(keep)]
    for h in HOLDS:
        q = g[g[f"x{h}"].notna()]; x = q[f"x{h}"]
        row = dict(group=name, hold=h, n=len(q), net=q[f"net{h}"].mean() * 100, xSPY=x.mean() * 100, t=nw(x, q.filed.dt.to_period("M"), h),
                   median=x.median() * 100, beat=(x > 0).mean() * 100, trim=x.sort_values().iloc[:-max(1, len(x) // 100)].mean() * 100,
                   xQQQ=(q[f"net{h}"] - q[f"qqq{h}"]).mean() * 100, xIWM=(q[f"net{h}"] - q[f"iwm{h}"]).mean() * 100)
        for k, m in P.items():
            s = x[m.reindex(x.index)]
            row |= {f"n {k}": len(s), k: s.mean() * 100}
        row["PASS"] = all(row[k] > 0 for k in P) and row["t"] >= 2 and row["trim"] > 0
        rows.append(row)
r = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("% per trade after costs; x = above that index; trim = best 1% removed; last columns = above S&P 500 in each sample\n")
print(r.round(2).to_string(index=False))
r.round(4).to_csv(f"{HERE}/results.csv", index=False)
