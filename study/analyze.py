"""Scores the rules in study/PLAN.md. python study/analyze.py insider|politician"""
import sys, numpy as np, pandas as pd
what = sys.argv[1]
HOLDS = [1, 5, 20, 60, 120, 250]
d = pd.read_csv(f"study/{what}.csv.gz", parse_dates=["filed", "traded"], dtype={"who": str}).sort_values("filed").reset_index(drop=True)
print("events", len(d), "priced", d.r5.notna().sum() if "r5" in d else 0, "by year:", d.groupby(d.filed.dt.year).size().to_dict())
print("days from trade to filing: median", (d.filed - d.traded).dt.days.median())
ok = (d.px >= 2) & (d.dv >= 5e5) & d.r1.notna()
if what == "insider":
    ok &= (d.paid / d.px_trade).between(.75, 1.25)
d["slip"] = np.select([d.dv >= 50e6, d.dv >= 10e6, d.dv >= 2e6], [.0005, .0015, .004], .01)


def crowd(x, days, floor, total=0):
    """People who bought the same stock in the window, counting only filings already public."""
    out = pd.Series(0, index=x.index)
    for t, g in x[x.usd >= floor].groupby("ticker"):
        f, tr, w, u = g.filed.values, g.traded.values, g.who.values, g.usd.values
        for i in range(len(g)):
            m = (f <= f[i]) & (tr >= f[i] - np.timedelta64(days, "D"))
            out[g.index[i]] = len(set(w[m])) if u[m].sum() >= total else 0
    return out


c = d[ok].copy()
if what == "insider":
    c2, c3 = crowd(c, 14, 10000), crowd(c, 30, 10000, 250000)
    boss = c.role.str.contains(r"chief exec|\bceo\b|chief fin|\bcfo\b|principal exec|principal fin", case=False)
    R = {"any >=10k": c.usd >= 1e4, "CEO/CFO >=100k": boss & (c.usd >= 1e5), "2+ insiders 14d": c2 >= 2, "3+ insiders 250k 30d": c3 >= 3,
         "single >=1M": c.usd >= 1e6, "quiet >=100k": (c.dv < 1e7) & (c.usd >= 1e5), "quiet 3+ insiders": (c.dv < 1e7) & (c3 >= 3),
         ">=100k after 20% fall": (c.usd >= 1e5) & (c.prior60 <= -.2)}
else:
    c2 = crowd(c, 30, 0)
    R = {"any": c.usd >= 0, ">=50k": c.usd >= 50000, "2+ members 30d": c2 >= 2, "quiet >=15k": (c.dv < 5e7) & (c.usd >= 15000),
         "filed within 10d": (c.filed - c.traded).dt.days.between(0, 10)}


def nw(x, m, h):
    """t-stat of monthly averages, allowing for overlapping holds (Newey-West)."""
    s = x.groupby(m).mean(); n = len(s)
    if n < 12: return np.nan
    e = s - s.mean(); L = h // 21 + 1
    v = (e @ e) / n + 2 * sum((1 - l / (L + 1)) * (e.values[l:] @ e.values[:-l]) / n for l in range(1, min(L, n - 1) + 1))
    return s.mean() / np.sqrt(v / n) if v > 0 else np.nan


rows = []
for name, mask in R.items():
    g = c[mask].drop_duplicates(["ticker", "filed"])
    keep, last = [], {}
    for i, t, f in zip(g.index, g.ticker, g.filed):
        if t not in last or (f - last[t]).days >= 30: keep.append(i); last[t] = f
    g = g.loc[keep]
    for h in HOLDS:
        q = g[g[f"r{h}"].notna()]
        net = q[f"r{h}"] - 2 * q.slip
        x, w = net - q[f"spy{h}"], net - q[f"iwm{h}"]
        row = dict(rule=name, hold=h)
        for lab, p in (("A", q.filed < "2022"), ("B", q.filed >= "2022")):
            a, m = x[p], q.filed[p].dt.to_period("M")
            trim = a[a < a.quantile(.99)].mean() if len(a) > 50 else np.nan
            row |= {f"n{lab}": len(a), f"xSPY{lab}": a.mean() * 100, f"t{lab}": nw(a, m, h), f"xIWM{lab}": w[p].mean() * 100, f"tr{lab}": trim * 100, f"med{lab}": a.median() * 100}
        late = (q[f"late{h}"] - 2 * q.slip - q[f"spy{h}"]).mean() * 100
        row |= dict(net=net.mean() * 100, gross_x=(q[f"r{h}"] - q[f"spy{h}"]).mean() * 100, win=(net > 0).mean() * 100, late=late, dead=q[f"dead{h}"].mean() * 100)
        row["PASS"] = all(row[f"xSPY{l}"] > 0 and row[f"t{l}"] >= 2 and row[f"xIWM{l}"] > 0 and row[f"tr{l}"] > 0 for l in "AB")
        rows.append(row)
r = pd.DataFrame(rows)
pd.set_option("display.width", 260)
print("A = 2016-2021, B = 2022-2026; % after slippage; x = above benchmark; tr = best 1% removed; late = one day later\n")
print(r.round(2).to_string(index=False))
r.round(4).to_csv(f"study/{what}_results.csv", index=False)
