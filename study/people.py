"""Follow-the-winners test from the addendum in study/PLAN.md. python study/people.py politician|insider"""
import sys, re, numpy as np, pandas as pd
what = sys.argv[1]
MIN = 10 if what == "politician" else 3
HOLDS = [60, 120, 250]
d = pd.read_csv(f"study/{what}.csv.gz", parse_dates=["filed", "traded"], dtype={"who": str}).sort_values("filed")
ok = (d.px >= 2) & (d.dv >= 5e5) & d.r1.notna()
if what == "insider":
    ok &= (d.paid / d.px_trade).between(.75, 1.25) & (d.usd >= 1e4)
else:                                            # one name per person across districts, titles and middle initials
    def person(w):
        w = re.sub(r"\(.*?\)|\b(Hon|Mr|Mrs|Ms|Dr|Jr|Sr|II|III|IV)\b\.?", " ", w)
        st = (re.search(r"\b([A-Z]{2})\d\d$", w.strip()) or [None, ""])[1]
        w = re.sub(r"\b[A-Z]{2}\d\d$", "", w.strip())
        if "," in w: a, b = w.split(",", 1); w = b + " " + a
        p = re.sub(r"[^A-Za-z\- ]", " ", w).split()
        return f"{p[0]} {p[-1]} {st}".strip().upper() if p else ""
    d["who"] = d.who.map(person)
d["slip"] = np.select([d.dv >= 50e6, d.dv >= 10e6, d.dv >= 2e6], [.0005, .0015, .004], .01)
d = d[ok].drop_duplicates(["who", "ticker", "filed"]).reset_index(drop=True)
for h in HOLDS:
    d[f"x{h}"], d[f"w{h}"] = d[f"r{h}"] - 2 * d.slip - d[f"spy{h}"], d[f"r{h}"] - 2 * d.slip - d[f"iwm{h}"]

# What was known about each person on each filing date: only buys whose 120-day result had finished.
d["known"] = pd.to_datetime(d.entry_day) + pd.offsets.BDay(125)
n, avg, beat = np.zeros(len(d)), np.full(len(d), np.nan), np.full(len(d), np.nan)
for _, g in d.groupby("who"):
    if len(g) <= MIN: continue
    kd, x = g.known.values, g.x120.values
    for i, f in zip(g.index, g.filed.values):
        past = x[(kd < f) & ~np.isnan(x)]
        n[i] = len(past)
        if len(past): avg[i], beat[i] = past.mean(), (past > 0).mean()
d["n"], d["avg"], d["beat"] = n, avg, beat
elig = d.n >= MIN
R = {"everyone with a record": elig, "winners": elig & (d.avg >= .02) & (d.beat > .5), "losers so far": elig & (d.avg < 0)}
if what == "politician":
    top, recs = [], {w: g[["known", "x120"]].dropna() for w, g in d.groupby("who")}
    for f in d.filed.unique():
        s = {w: r.x120[r.known < f] for w, r in recs.items()}
        s = {w: v.mean() for w, v in s.items() if len(v) >= MIN and v.mean() > 0}
        top += [(f, w) for w in sorted(s, key=s.get, reverse=True)[:10]]
    top = set(top)
    R["top 10 that day"] = pd.Series([(f, w) in top for f, w in zip(d.filed.values, d.who)], index=d.index)


def nw(x, m, h):
    s = x.groupby(m).mean(); k = len(s)
    if k < 12: return np.nan
    e = s - s.mean(); L = h // 21 + 1
    v = (e @ e) / k + 2 * sum((1 - l / (L + 1)) * (e.values[l:] @ e.values[:-l]) / k for l in range(1, L + 1))
    return s.mean() / np.sqrt(v / k) if v > 0 else np.nan


def dedupe(g):
    keep, last = [], {}
    for i, t, f in zip(g.index, g.ticker, g.filed):
        if t not in last or (f - last[t]).days >= 30: keep.append(i); last[t] = f
    return g.loc[keep]


rows = []
for name, m in R.items():
    g = dedupe(d[m])
    for h in HOLDS:
        q = g[g[f"x{h}"].notna()]; row = dict(group=name, hold=h, people=q.who.nunique())
        for lab, p in (("A", q.filed < "2022"), ("B", q.filed >= "2022")):
            a = q[f"x{h}"][p]
            row |= {f"n{lab}": len(a), f"xSPY{lab}": a.mean() * 100, f"t{lab}": nw(a, q.filed[p].dt.to_period("M"), h), f"xIWM{lab}": q[f"w{h}"][p].mean() * 100,
                    f"tr{lab}": a[a < a.quantile(.99)].mean() * 100 if len(a) > 50 else np.nan, f"med{lab}": a.median() * 100}
        row["PASS"] = all(row[f"xSPY{l}"] > 0 and row[f"t{l}"] >= 2 and row[f"xIWM{l}"] > 0 and row[f"tr{l}"] > 0 for l in "AB")
        rows.append(row)
pd.set_option("display.width", 220)
r = pd.DataFrame(rows).round(2); print(r.to_string(index=False)); r.to_csv(f"study/{what}_people_results.csv", index=False)

# Does a person's past predict their future? Correlation across people between the two halves.
h = d.assign(B=d.filed >= "2022").groupby(["who", "B"]).x120.agg(["mean", "count"]).unstack()
h = h[(h["count"] >= MIN).all(axis=1)]
print("people with enough buys in both halves:", len(h), "rank correlation of their results:", round(h["mean"].rank().corr()[True][False], 2) if len(h) > 5 else None)
if what == "politician":
    b = d.groupby("who").agg(buys=("x120", "count"), avg120=("x120", "mean"), avg250=("x250", "mean"))
    print("\nHINDSIGHT best (20+ buys):\n", (b[b.buys >= 20].sort_values("avg120", ascending=False).head(12) * [1, 100, 100]).round(1))
    p = d[d.who.str.contains("PELOSI")]
    print("\nPelosi stock buys:\n", p[["filed", "traded", "ticker", "usd", "r120", "spy120", "r250", "spy250"]].round(3).to_string(index=False))
    print("\nHINDSIGHT picks named by press rankings (copying their disclosed stock buys, above SPY):")
    for w in ("PELOSI", "ROUZER", "WYDEN", "SESSIONS"):
        p = d[d.who.str.contains(w)]
        for lab, q in (("all", p), ("to 2021", p[p.filed < "2022"]), ("2022 on", p[p.filed >= "2022"])):
            print(f"{w:9}{lab:8} buys {len(q):4} last filed {q.filed.max():%Y-%m-%d}" if len(q) else f"{w:9}{lab:8} no buys",
                  *(f"| {h}d n={q[f'x{h}'].count()} avg {q[f'x{h}'].mean()*100:.1f} median {q[f'x{h}'].median()*100:.1f} beat {(q[f'x{h}'].dropna()>0).mean()*100:.0f}%" for h in HOLDS if len(q)))
