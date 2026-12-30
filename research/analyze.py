"""Score the replay as fixed in PLAN.md. usage: analyze.py OUTDIR [--final]   (--final opens the test period)"""
import json, sys
import numpy as np, pandas as pd
D = sys.argv[1]; FINAL = "--final" in sys.argv
TR, VA, TE = ("2026-05-13", "2026-08-31"), ("2026-09-01", "2026-10-09"), ("2026-10-12", "2026-11-20")
SEEN = ("2026-11-23", "2026-12-31")
COST = 0.1
rng = np.random.default_rng(7)
per = lambda d, p: d[(d["day"] >= p[0]) & (d["day"] <= p[1])]


def ci(df, col, n=4000):
    g = df.groupby("day")[col].agg(["sum", "count"]).values
    if len(g) < 3:
        return (np.nan, np.nan)
    i = rng.integers(0, len(g), (n, len(g)))
    return tuple(float(x) for x in np.round(np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5]), 3))


def diff_ci(a, b, col, n=4000):
    days = sorted(set(a["day"]) | set(b["day"]))
    f = lambda d: d.groupby("day")[col].agg(["sum", "count"]).reindex(days).fillna(0).values
    A, B = f(a), f(b)
    i = rng.integers(0, len(days), (n, len(days)))
    with np.errstate(all="ignore"):
        x = A[i, 0].sum(1) / A[i, 1].sum(1) - B[i, 0].sum(1) / B[i, 1].sum(1)
    return tuple(float(z) for z in np.round(np.nanpercentile(x, [2.5, 97.5]), 3))


def no_best(df, col, k=3):
    top = df.groupby("day")[col].sum().nlargest(k).index
    return df[~df["day"].isin(top)][col].mean()


def sim(s, p, mode="A", stop_mult=1.0):
    """Net R (planned risk) for one setup. p: path rows; R measured from the trigger. None = no trade."""
    risk = s.risk_pct / 100
    m, o, fav, adv, c = (p[k].values for k in ("m", "o", "fav", "adv", "c"))
    end = s.mins_to_close - 5
    stop = -stop_mult
    if mode == "OLD":
        k, fill = np.searchsorted(m, 5), 0.0
    elif mode == "A":
        k = np.searchsorted(m, 7)
        if k >= len(m) or m[k] >= end: return None
        fill = o[k]
        if fill <= -1 or abs(fill) > 1: return None
    elif mode == "B":
        k = np.searchsorted(m, 2)
        hit = [j for j in range(k, len(m)) if m[j] < 15 and fav[j] >= 0]
        if not hit: return None
        k = hit[0]; fill = max(o[k], 0.0)
    elif mode == "C":
        k = np.searchsorted(m, 7)
        if k >= len(m) or o[k] <= -1: return None
        hit = [j for j in range(k, len(m)) if m[j] < 22 and adv[j] <= 0]
        if not hit: return None
        k = hit[0]; fill = min(o[k], 0.0)
    t0, ex, checked = (m[k] if k < len(m) else 0), None, False
    if mode == "OLD": t0 = 0
    for j in range(k, len(m)):
        if m[j] >= end: ex = o[j]; break
        if adv[j] <= stop:
            ex = min(o[j], stop) if j > k else stop; break
        if not checked and m[j] - t0 >= 59:
            checked = True
            if (c[j] - fill) / stop_mult < 0.5: ex = c[j]; break
    if ex is None:
        if k >= len(m): return None
        ex = c[-1]
    return ex - fill, risk          # gross R, risk fraction


def run(S, P, mode, mult=1.0, cost=COST):
    out = []
    for s in S.itertuples():
        r = sim(s, P[s.id], mode, mult)
        if r is None: continue
        g, risk = r
        out.append((s.id, s.day, s.entry_utc, s.side, s.etb, s.spy_open_side, g - 2 * cost / 100 / risk, g * risk * 100 - 2 * cost))
    return pd.DataFrame(out, columns=["id", "day", "entry_utc", "side", "etb", "spy", "r", "pct"])


def cap5(d): return d.sort_values("entry_utc").groupby("day").head(5)


def line(name, d, base=None):
    if not len(d): print(f"{name:34s} none"); return
    x = f"{name:34s} n={len(d):5d} win={np.mean(d.r > 0):.0%} R={d.r.mean():+.3f} {ci(d, 'r')} no-best3={no_best(d, 'r'):+.3f} | %={d.pct.mean():+.3f} {ci(d, 'pct')} no-best3={no_best(d, 'pct'):+.3f}"
    if base is not None: x += f" | vs A: R {diff_ci(d, base, 'r')} % {diff_ci(d, base, 'pct')}"
    print(x)


def part1():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    S0 = pd.read_csv(f"{D}/setups.csv")
    P = dict(list(pd.read_csv(f"{D}/paths.csv.gz").groupby("id")))
    meta = {"id", "feed", "day", "ticker", "entry_utc", "mins_to_close", "etb", "listed", "headline"}
    X = [c for c in S0 if c not in meta]
    mk = {"ridge": lambda: make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(np.logspace(1, 5, 9))),
          "trees": lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.04, min_samples_leaf=60, l2_regularization=10, random_state=0)}
    periods = [("train", TR), ("validation", VA)] + ([("FINAL TEST", TE), ("seen before", SEEN)] if FINAL else [])
    for feed in ("iex", "sip"):
        S = S0[S0.feed == feed]
        arms = {"OLD backtest fills": run(S, P, "OLD"), "A today's rules": run(S, P, "A"), "B waiting stop order": run(S, P, "B"),
                "C limit at planned price": run(S, P, "C"), "D double stop": run(S, P, "A", 2.0)}
        A = arms["A today's rules"]
        arms["E with the market"] = A[A.spy > 0]
        F = S.merge(A[["id", "r", "pct"]], on="id"); F["y"] = F.r.clip(-1.5, 5)
        tr, va = per(F, TR), per(F, VA)
        best = None
        for k, f in mk.items():
            mdl = f().fit(tr[X], tr.y); pt, pv = mdl.predict(tr[X]), mdl.predict(va[X])
            for share in (0.5, 0.3):
                keep = va[pv >= np.quantile(pv, 1 - share)]
                print(f"  [{feed}] validation model={k} keep={share:.0%} n={len(keep)} R={keep.r.mean():+.3f} (all {va.r.mean():+.3f}) corr={np.corrcoef(pv, va.y)[0, 1]:+.3f}")
                if best is None or keep.r.mean() > best[0]: best = (keep.r.mean(), k, share)
        _, k, share = best
        thr = np.quantile(mk[k]().fit(tr[X], tr.y).predict(va[X]), 1 - share)
        full = pd.concat([tr, va]); mdl = mk[k]().fit(full[X], full.y)
        later = F[F.day > VA[1]]
        kept = later[mdl.predict(later[X]) >= thr] if len(later) else later
        kv = va[mk[k]().fit(tr[X], tr.y).predict(va[X]) >= thr]
        ids = set(kept.id) | set(kv.id)
        arms[f"F model ({k}, {share:.0%})"] = A[A.id.isin(ids)]
        for name, p in periods:
            b = per(A, p); print(f"\n== {feed.upper()} setups, {name} {p[0]}..{p[1]}, {b.day.nunique()} days")
            for a, d in arms.items(): line(a, per(d, p), None if a[0] in "OA" else b)
            line("A long", b[b.side > 0]); line("A short", b[b.side < 0]); line("A short, borrowable now", b[(b.side < 0) & (b.etb == 1)])
            live = b[(b.side > 0) | (b.etb == 1)]
            line("A live-like, first 5 a day", cap5(live)); f = per([v for q, v in arms.items() if q[0] == "F"][0], p)
            line("F live-like, first 5 a day", cap5(f[(f.side > 0) | (f.etb == 1)]), cap5(live))
            for cst in (0.05, 0.2): z = per(run(per(S, p), P, "A", cost=cst), p); print(f"   A at {cst}% per fill: R={z.r.mean():+.3f} %={z.pct.mean():+.3f}")


def part2():
    import scipy.sparse as sp
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    d = pd.read_csv(f"{D}/direction.csv.gz"); W = sp.load_npz(f"{D}/words.npz").tocsr().astype(float)
    vocab = json.load(open(f"{D}/vocab.json"))
    N = ["overnight", "react", "day_ret", "react_vol", "last_bar", "ret5d", "ret20d", "range20", "log_dv", "spy_day", "min_since_open", "n_posts", "sent", "log_price"]
    for tgt in ("eod", "60m", "next"):
        y = d[f"ret_{tgt}"] - d[f"spy_{tgt}"]
        ok = y.notna().values & (d[f"ret_{tgt}"].abs() < 60).values
        q = d[ok].reset_index(drop=True); Wq = W[np.where(ok)[0]]; q["y"] = y[ok].values; q["up"] = (q.y > 0).astype(int)
        # train on clear moves count more: weight by size, capped
        w = q.y.abs().clip(0.1, 5).values
        ix = lambda p: np.where((q.day >= p[0]) & (q.day <= p[1]))[0]
        tr, va, late = ix(TR), ix(VA), np.where(q.day > VA[1])[0]
        lr = lambda C: LogisticRegression(C=C, max_iter=400, solver="liblinear")
        gb = lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.04, min_samples_leaf=200, l2_regularization=10, random_state=0)
        Cs = {C: roc_auc_score(q.up[va], lr(C).fit(Wq[tr], q.up[tr], w[tr]).decision_function(Wq[va])) for C in (0.0003, 0.001, 0.003, 0.01, 0.03)}
        C = max(Cs, key=Cs.get)
        def oof(idx):  # by-date blocks inside the training rows
            z = np.zeros(len(idx)); days = q.day.values[idx]; blocks = np.array_split(np.unique(days), 5)
            for b in blocks:
                h = np.isin(days, b); z[h] = lr(C).fit(Wq[idx[~h]], q.up[idx[~h]], w[idx[~h]]).decision_function(Wq[idx[h]])
            return z
        def fitpred(fi, pi):
            t = lr(C).fit(Wq[fi], q.up[fi], w[fi]); s_f, s_p = oof(fi), t.decision_function(Wq[pi])
            a, b = q.loc[fi, N], q.loc[pi, N]
            r = gb().fit(a, q.up[fi], w[fi]).predict_proba(b)[:, 1] - 0.5
            both = gb().fit(a.assign(words=s_f), q.up[fi], w[fi]).predict_proba(b.assign(words=s_p))[:, 1] - 0.5
            return {"words": s_p, "reaction": r, "both": both, "keyword sentiment": q.sent[pi].values, "keep going": q.react[pi].values, "fade": -q.react[pi].values}, t
        pv, _ = fitpred(tr, va)
        cut = {k: np.quantile(np.abs(v), 0.9) for k, v in pv.items()}
        def show(name, idx, preds):
            print(f"\n== DIRECTION to {tgt}, {name}: {len(idx)} stock-days, {q.day[idx].nunique()} days, up {q.up[idx].mean():.1%}")
            for k, v in preds.items():
                nz = v != 0; yy = q.y.values[idx]
                hit = np.mean(np.sign(v[nz]) == np.sign(yy[nz]))
                c = (np.abs(v) >= cut[k]) & nz
                t = pd.DataFrame({"day": q.day.values[idx][c], "p": np.sign(v[c]) * yy[c] - 2 * COST})
                auc = roc_auc_score(q.up[idx], v)
                if len(t): print(f"{k:18s} right={hit:.1%} auc={auc:.3f} | confident n={len(t):5d} right={np.mean(t.p + 2 * COST > 0):.1%} net%={t.p.mean():+.3f} {ci(t, 'p')} no-best3={no_best(t, 'p'):+.3f}  up/down {np.sum(v[c] > 0)}/{np.sum(v[c] < 0)}")
        print(f"\nword model C by validation AUC: { {k: round(v, 3) for k, v in Cs.items()} }")
        show("validation", va, pv)
        if FINAL and len(late):
            pl, t = fitpred(np.r_[tr, va], late)
            for name, p in (("FINAL TEST", TE), ("seen before", SEEN)):
                m = (q.day.values[late] >= p[0]) & (q.day.values[late] <= p[1])
                show(name, late[m], {k: v[m] for k, v in pl.items()})
            m = (q.day.values[late] >= TE[0]) & (q.day.values[late] <= TE[1]); nm = m & (q.named.values[late] == 1)
            print("both, only stocks with a known name:", f"auc={roc_auc_score(q.up[late[nm]], pl['both'][nm]):.3f} n={nm.sum()}")
            o = np.argsort(t.coef_[0]); print("down words:", [vocab[i] for i in o[:25]]); print("up words:", [vocab[i] for i in o[::-1][:25]])
        if tgt == "eod":
            types = {"earnings beat": "beats", "earnings miss": "misses", "offering": "offering", "FDA": "fda", "raises target": "raises price|raises target", "lowers target": "lowers price|lowers target", "upgrade": "upgrades", "downgrade": "downgrades", "contract": "contract", "acquire": "acquire|acquisition", "class action": "class action", "guidance": "guidance"}
            V = {v: i for i, v in enumerate(vocab)}; use = np.r_[tr, va, late] if FINAL else np.r_[tr, va]
            for k, words in types.items():
                cols = [V[x] for x in words.split("|") if x in V]
                if not cols: continue
                h = use[np.asarray(Wq[use][:, cols].sum(1)).ravel() > 0]; z = q.loc[h]
                if len(z) > 20: print(f"type {k:14s} n={len(z):5d} first reaction={z.react.mean():+.2f}% then to close vs SPY={z.y.mean():+.3f}% {ci(z, 'y')} up {z.up.mean():.1%}")


part1() if "--p1" in sys.argv else part2() if "--p2" in sys.argv else (part1(), part2())
