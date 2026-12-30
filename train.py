#!/usr/bin/env python3
"""
train.py - learn which online-activity patterns precede real price moves.

Data: dataset/signals.csv joined to dataset/outcomes.csv on signal_id.
  - Only REAL rows (is_synthetic == 0) unless --include-synthetic is passed.
  - Only outcomes with status 'ok'; missing prices are excluded, never 0.
Target: up / down / flat at LABEL_HORIZON (default: entry -> same-day close),
        threshold MOVE_THRESHOLD_PCT (default 3%).
Split: chronological. Oldest 60% train, next 20% validation (picks the alert
       threshold), newest 20% test (reported). A 1-day gap between parts
       stops overlapping events leaking across the split.

The model is marked "trusted" only if on the untouched test set it beats the
"alert on everything" baseline. The scanner ignores an untrusted model.

Also writes model/metrics.json with what the data says: hit rates by post
count, engagement, sentiment, catalyst and subreddit, and how often the
chatter's sentiment pointed the right way.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import engine as E

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")

MIN_TEST = 60          # test rows needed before a model can be trusted
MIN_TEST_MOVES = 15    # big moves needed in the test set
LIFT_NEEDED = 1.2      # precision must beat the base rate by 20%
SLIPPAGE_PCT = float(os.getenv("SLIPPAGE_PCT", "0.1"))   # per fill, applied to every replayed trade
DAILY_LOSS_LIMIT_R = float(os.getenv("DAILY_LOSS_LIMIT_R", "4"))  # same as the scanner's
_MINUTES: dict = {}   # 1-minute bars already downloaded this run
ENTRIES_PER_DAY = 5    # live cap on ENTRY alerts (scanner MAX_ENTRIES_PER_DAY)
OPEN_PICKS = 5         # overnight news names watched at each open
ALERTS_PER_DAY = 5     # target in-hours alerts per trading day when picking the threshold


def load(include_synthetic: bool = False) -> pd.DataFrame:
    s = E.read_csv(E.SIGNALS_CSV, E.SIGNAL_FIELDS)
    o = E.read_csv(E.OUTCOMES_CSV, E.OUTCOME_FIELDS)
    if s.empty or o.empty:
        return pd.DataFrame()
    if not include_synthetic:
        s = s[s["is_synthetic"].astype(str) != "1"]
    o = o[o["status"] == "ok"]
    df = s.merge(o[["signal_id", "entry_utc", "price_resolution", "ret_60m", "ret_eod", "ret_1d",
                    "max_up_1d", "max_down_1d"]], on="signal_id", how="inner")
    df["ret"] = pd.to_numeric(df[E.LABEL_HORIZON], errors="coerce")
    df = df.dropna(subset=["ret"])
    df["label"] = df["ret"].map(E.label_from_return)
    df["big"] = (df["label"] != "flat").astype(int)
    df["t"] = pd.to_datetime(df["signal_utc"], utc=True)
    # drop news the feed tagged with the wrong company (same check the scanner uses live)
    names = E.ticker_names()
    if names:
        news = df["signal_id"].str.startswith("NEWS-")
        bad = news & ~pd.Series([E.news_is_about(t, x.replace(" || ", " "), names)
                                 for t, x in zip(df["ticker"], df["titles"].fillna(""))], index=df.index)
        log.info("dropping %d news signals about a different company", int(bad.sum()))
        df = df[~bad]
    return df.sort_values("t").reset_index(drop=True)


def chrono_split(df: pd.DataFrame, gap_days: int = 1):
    n = len(df)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    tr, va, te = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    gap = pd.Timedelta(days=gap_days)
    if len(tr) and len(va):
        va = va[va["t"] > tr["t"].max() + gap]
    if len(va) and len(te):
        te = te[te["t"] > va["t"].max() + gap]
    return tr, va, te


def fit(tr: pd.DataFrame):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))
    clf.fit(E.feature_matrix(tr).values, tr["label"].values)
    return clf


def p_big(clf, df: pd.DataFrame) -> np.ndarray:
    proba = clf.predict_proba(E.feature_matrix(df).values)
    classes = list(clf.classes_)
    return 1.0 - (proba[:, classes.index("flat")] if "flat" in classes else 0.0)


def pr_at(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / int((y == 1).sum()) if (y == 1).sum() else 0.0
    return prec, rec, tp, fp


def describe(df: pd.DataFrame) -> dict:
    """Plain hit rates the person can read, independent of the model."""
    out = {}
    if df.empty:
        return out
    out["overall_big_move_rate"] = round(float(df["big"].mean()), 3)

    def rate(g):
        return {str(k): {"n": int(len(v)), "big_move_rate": round(float(v["big"].mean()), 3)} for k, v in g}

    out["by_post_count"] = rate(df.groupby(pd.cut(pd.to_numeric(df["n_posts"]), [0, 1, 2, 3, 5, 10, 1e9]), observed=True))
    out["by_score_max"] = rate(df.groupby(pd.cut(pd.to_numeric(df["score_max"]), [-1, 10, 50, 200, 1000, 1e9]), observed=True))
    sent = pd.to_numeric(df["sentiment_mean"])
    out["by_sentiment"] = rate(df.groupby(np.where(sent > 0.15, "bullish", np.where(sent < -0.15, "bearish", "mixed"))))
    out["by_catalyst"] = {k: {"n": int(df[k].astype(int).sum()),
                              "big_move_rate": round(float(df.loc[df[k].astype(int) == 1, "big"].mean()), 3) if df[k].astype(int).sum() else None}
                          for k in E.CATALYSTS}
    subs = df.assign(sub=df["sources"].str.split("|")).explode("sub")
    out["by_source"] = rate(subs.groupby("sub"))
    moved = df[df["big"] == 1]
    if len(moved):
        polar = moved[sent.loc[moved.index].abs() > 0.15]
        agree = ((pd.to_numeric(polar["sentiment_mean"]) > 0) == (polar["ret"] > 0)).mean() if len(polar) else None
        out["sentiment_direction_hit_rate"] = None if agree is None else round(float(agree), 3)
        out["opposite_direction_moves"] = int(len(polar) - round((agree or 0) * len(polar)))
    out["median_minutes_first_post_to_entry"] = float(
        ((pd.to_datetime(df["entry_utc"], utc=True) - pd.to_datetime(df["first_post_utc"], utc=True)).dt.total_seconds() / 60).median())
    return out


def minute_bars(ticker: str, entry_time, close) -> pd.DataFrame:
    """1-minute bars from the entry to the close (Alpaca), to score a trade at realistic prices."""
    key = (ticker, E.iso(entry_time))
    if key not in _MINUTES:
        _MINUTES[key] = E.alpaca_bars(ticker, entry_time, close, "1Min")
    return _MINUTES[key]


def slip_cost(t: dict, pct: float) -> float:
    """R lost to slippage of `pct` percent on both the entry and the exit fill."""
    risk = abs(float(t["entry"]) - float(t["stop"]))
    fill = float(t["fill"] if t.get("fill") is not None else t["entry"])
    px = fill + float(t["exit_price"] if t.get("exit_price") is not None else fill)
    return px * pct / 100 / risk if risk else 0.0


def loss_limited(trades: list[dict], per_day: int, limit_r: float) -> list[dict]:
    """The live rule: no new entry once the day's results so far plus 1R for each
    still-open trade reach -limit_r. Exit times aren't replayed, so earlier trades
    count at their final result (an approximation)."""
    out, by_day = [], {}
    for t in sorted((t for t in trades if t["r"] is not None), key=lambda t: t["entry_utc"]):
        d = by_day.setdefault(t["entry_utc"][:10], [])
        if len(d) >= per_day or sum(x["r"] for x in d) <= -limit_r:
            continue
        d.append(t)
        out.append(t)
    return out


def entry_backtest(sig: pd.DataFrame, bars_fn=None) -> dict:
    """Replay the live WATCH -> ENTRY logic on real signals (rows of signals.csv
    with a 't' column). Price picks the direction (timing.evaluate_either),
    exactly as the live scanner does. One setup per ticker per day."""
    import timing as Tm

    sig = sig.copy()
    inh = sig["in_market_hours"].astype(str) == "1"
    sig["when"] = np.where(inh, "in_hours", "at_open")
    # overnight / pre-market news: the live scanner holds it and watches from the
    # next open. Only news within 18 hours of that open counts (no weekend carry).
    opens: dict = {}
    starts = []
    for t, ih in zip(sig["t"], inh):
        if ih:
            starts.append(t)
            continue
        k = t.floor("h")
        if k not in opens:
            opens[k] = pd.Timestamp(E.next_session_open(k.to_pydatetime())[0])
        o = opens[k]
        starts.append(o if o >= t and o - t <= pd.Timedelta(hours=18) else pd.NaT)
    sig["t"] = pd.to_datetime(pd.Series(starts, index=sig.index), utc=True)
    sig = sig[sig["t"].notna()].sort_values("t")
    if sig.empty:
        return {"trades": 0}
    if bars_fn is None and E.alpaca_headers():
        import backfill as B
        ab = B.AlpacaBarCache(sig["t"].min().to_pydatetime() - timedelta(days=10), E.utc_now())
        bars_fn = lambda t: ab(t)
    if bars_fn is None:
        cache: dict = {}

        def bars_fn(t):
            if t not in cache:
                try:
                    import yfinance as yf
                    df = yf.Ticker(t).history(period="60d", interval="5m", prepost=False, auto_adjust=False)
                    df.index = df.index.tz_convert("UTC")
                    cache[t] = df[["Open", "High", "Low", "Close", "Volume"]]
                except Exception:
                    cache[t] = pd.DataFrame()
            return cache[t]

    trades, funnel, seen = [], {}, set()
    for _, r in sig.iterrows():
        key = (r["ticker"], r["t"].date())
        if key in seen:
            continue
        seen.add(key)
        b = bars_fn(r["ticker"])
        if b is None or b.empty:
            funnel["no_bars"] = funnel.get("no_bars", 0) + 1
            continue
        win = b[(b.index >= r["t"] - pd.Timedelta(days=8)) & (b.index <= r["t"] + pd.Timedelta(hours=9))]
        prior = win[win.index + Tm.BAR <= r["t"]]
        if prior.empty:
            funnel["no_prior_bars"] = funnel.get("no_prior_bars", 0) + 1
            continue
        ref = float(prior["Close"].iloc[-1])
        upto = win[win.index + Tm.BAR <= r["t"] + pd.Timedelta(minutes=60)]
        st, side = Tm.evaluate_either(upto, r["t"].to_pydatetime(), ref)
        if st.stage == "entry" and side:
            sess = E.market_session_at(st.entry_time)
            close = sess[1] if sess else st.entry_time
            if E.alpaca_headers():
                ex = Tm.simulate_live(minute_bars(r["ticker"], st.entry_time, close), st, side, close)
                if ex["r"] is None:   # the live scanner would have skipped it: price already gone
                    funnel["price_moved_before_fill"] = funnel.get("price_moved_before_fill", 0) + 1
                    continue
            else:
                ex = Tm.simulate_exit(win, st, side, close)
            trades.append({"ticker": r["ticker"], "signal_id": r["signal_id"], "side": side, "when": r["when"],
                           "sentiment": float(r.get("sentiment_mean") or 0),
                           "entry_utc": E.iso(st.entry_time), "entry": round(st.entry_price, 4),
                           "stop": round(st.stop, 4), **ex})
            t = trades[-1]
            if t["r"] is not None:  # fills a bit worse than planned, on the way in and out
                t["r_gross"] = t["r"]
                t["r"] = round(t["r_gross"] - slip_cost(t, SLIPPAGE_PCT), 3)
            funnel["entry"] = funnel.get("entry", 0) + 1
        else:
            k = st.reason or "no_entry_within_60m"
            funnel[k] = funnel.get(k, 0) + 1

    def sens(ts):
        out = {}
        for pct in (0.0, 0.05, 0.1, 0.2, 0.3):
            rs = [t["r_gross"] - slip_cost(t, pct) for t in ts if t.get("r_gross") is not None]
            out[f"{pct:g}%"] = round(float(np.mean(rs)), 3) if rs else None
        return out

    def summ(ts):
        rs = [t["r"] for t in ts if t["r"] is not None]
        if not rs:
            return {"trades": 0}
        return {"trades": len(rs), "win_rate": round(sum(x > 0 for x in rs) / len(rs), 3),
                "avg_r": round(float(np.mean(rs)), 3), "median_r": round(float(np.median(rs)), 3),
                "total_r": round(float(np.sum(rs)), 1),
                "exits": pd.Series([t["exit"] for t in ts]).value_counts().to_dict()}

    res = {"period": f"{sig['t'].min().date()} to {sig['t'].max().date()}", "watches_replayed": len(seen),
           "funnel": funnel, **summ(trades),
           "by_side": {"long": summ([t for t in trades if t["side"] > 0]), "short": summ([t for t in trades if t["side"] < 0])},
           "by_when": {w: summ([t for t in trades if t["when"] == w]) for w in ("in_hours", "at_open")},
           "trading_days": int(len({t["entry_utc"][:10] for t in trades})),
           "slippage_pct_each_way": SLIPPAGE_PCT,
           "fills": "live-like 1-minute" if E.alpaca_headers() else "planned price (optimistic)",
           "avg_r_by_slippage": sens(trades),
           # a $1,000 account can't short: what the long side alone did, first 5 setups a day
           "first_per_day_long_only": summ(loss_limited([t for t in trades if t["side"] > 0], ENTRIES_PER_DAY, 1e9)),
           "avg_usd_per_trade_at_150_position": round(float(np.mean(
               [t["r"] * 150 * abs(t["entry"] - t["stop"]) / t["entry"] for t in trades if t["r"] is not None] or [0])), 3),
           "first_per_day": summ([t for t in sorted(trades, key=lambda t: t["entry_utc"])
                                  if sum(1 for u in trades if u["entry_utc"][:10] == t["entry_utc"][:10]
                                         and u["entry_utc"] < t["entry_utc"]) < ENTRIES_PER_DAY]),
           "examples": trades[-8:]}
    try:
        pd.DataFrame(trades).to_csv(os.path.join(E.DATA_DIR, "entry_backtest_trades.csv"), index=False)
    except Exception:
        pass
    return res


def source_stats(df: pd.DataFrame, shrink: int = 200) -> tuple[dict, dict]:
    """Big-move rate by source family (news, stocktwits, reddit, bluesky, ...).
    Weight = rate / overall rate, shrunk toward 1 when a source has few signals.
    The live scanner multiplies its hype ranking by this weight."""
    base = float(df["big"].mean()) if len(df) else 0.0
    fam = df["sources"].fillna("").map(lambda v: {x.split("/", 1)[0] for x in str(v).split("|") if x})
    stats, weights = {}, {}
    for f in sorted(set().union(*fam)) if len(fam) else []:
        m = fam.map(lambda x: f in x)
        n, rate = int(m.sum()), float(df.loc[m, "big"].mean())
        k = n / (n + shrink)
        w = 1 + (rate / base - 1) * k if base else 1.0
        stats[f] = {"n": n, "big_move_rate": round(rate, 3)}
        weights[f] = round(w, 3)
    return stats, weights


def live_stats() -> dict:
    """Real results from the live scanner: ENTRY alerts joined with their Alpaca
    paper trades, overall and by the source that mentioned the stock first."""
    p_ent, p_pap = os.path.join(E.DATA_DIR, "live_entries.csv"), os.path.join(E.DATA_DIR, "paper_trades.csv")
    if not os.path.exists(p_ent):
        return {"entries": 0}
    ent = pd.read_csv(p_ent, dtype=str, keep_default_na=False)
    out = {"entries": int((ent["sent"] == "1").sum()), "skipped_by_cap": int((ent["skipped"] != "").sum())}
    if os.path.exists(p_pap):
        pap = pd.read_csv(p_pap, dtype=str, keep_default_na=False)
        j = pap.merge(ent[["signal_id", "first_source", "spike", "lead_min"]], on="signal_id", how="left")
        j["r"] = pd.to_numeric(j["r"], errors="coerce")
        j = j.dropna(subset=["r"])
        if len(j):
            out.update(paper_trades=int(len(j)), win_rate=round(float((j["r"] > 0).mean()), 3),
                       avg_r=round(float(j["r"].mean()), 3), total_r=round(float(j["r"].sum()), 2),
                       pnl_usd=round(float(pd.to_numeric(j["pnl_usd"], errors="coerce").sum()), 2),
                       days=int(j["opened_utc"].str[:10].nunique()),
                       paper_balance_usd=round(100000 + float(pd.to_numeric(j["pnl_usd"], errors="coerce").sum()), 2))
            g = j.groupby(j["first_source"].replace("", "unknown"))
            out["by_first_source"] = {k: {"n": int(len(v)), "avg_r": round(float(v["r"].mean()), 3),
                                          "median_lead_min": float(pd.to_numeric(v["lead_min"], errors="coerce").median())
                                          if v["lead_min"].ne("").any() else None}
                                      for k, v in g}
            sp = pd.to_numeric(j["spike"], errors="coerce")
            if sp.notna().sum() >= 10:
                hi = j[sp >= sp.median()]
                out["high_spike_avg_r"] = round(float(hi["r"].mean()), 3)
                out["low_spike_avg_r"] = round(float(j[sp < sp.median()]["r"].mean()), 3)
    return out


def shadow_trades(bars_fn=None, now: datetime | None = None) -> dict:
    """Score every live setup in live_entries.csv as a pretend trade (alerted or not:
    past the daily cap, untradable on Alpaca, loss limit, late), on 1-minute bars at the
    price the live scanner could have got (timing.simulate_live). Writes
    dataset/shadow_trades.csv; a setup is scored once its session has closed. Rows scored
    the old way (at the planned price, no `fill` column) are scored again."""
    import timing as Tm
    p_ent = os.path.join(E.DATA_DIR, "live_entries.csv")
    p_out = os.path.join(E.DATA_DIR, "shadow_trades.csv")
    if not os.path.exists(p_ent):
        return {"setups": 0}
    now = E.to_utc(now or E.utc_now())
    ent = pd.read_csv(p_ent, dtype=str, keep_default_na=False)
    done = pd.read_csv(p_out, dtype=str, keep_default_na=False) if os.path.exists(p_out) else pd.DataFrame()
    if "fill" not in done.columns:
        done = pd.DataFrame()
    have = set(done["signal_id"]) if len(done) else set()
    todo = ent[~ent["signal_id"].isin(have)]
    rows = []
    if len(todo):
        for _, r in todo.iterrows():
            et = E.to_utc(r["entry_utc"])
            sess = E.market_session_at(et)
            close = sess[1] if sess else et
            if now < close + timedelta(minutes=30):
                continue  # session not over yet
            b = (bars_fn or minute_bars)(r["ticker"], et, close)
            if b is None or b.empty:
                continue
            st = Tm.Setup(stage="entry", entry_price=float(r["entry"]), stop=float(r["stop"]), entry_time=et)
            ex = Tm.simulate_live(b, st, int(r["side"]), close)
            t = {"entry": r["entry"], "stop": r["stop"], "exit_price": ex["exit_price"], "fill": ex["fill"]}
            filled = ex["r"] is not None   # else the price had already gone: recorded, not counted
            sent = r.get("sent") == "1"
            rows.append({"signal_id": r["signal_id"], "ticker": r["ticker"], "side": r["side"],
                         "entry_utc": r["entry_utc"], "entry": r["entry"], "stop": r["stop"],
                         "alerted": int(sent), "why_not": "" if sent else r.get("skipped", ""),
                         "spike": r.get("spike", ""), "first_source": r.get("first_source", ""),
                         "fill": ex["fill"] if filled else "", "exit": ex["exit"],
                         "exit_price": ex["exit_price"] if filled else "", "r_gross": ex["r"] if filled else "",
                         "r": round(ex["r"] - slip_cost(t, SLIPPAGE_PCT), 3) if filled else ""})
    allr = pd.concat([done, pd.DataFrame(rows, dtype=str)], ignore_index=True) if rows else done
    if rows:
        allr.to_csv(p_out, index=False)
    if not len(allr):
        return {"setups": 0}
    allr["r"] = pd.to_numeric(allr["r"], errors="coerce")
    n_all, allr = len(allr), allr.dropna(subset=["r"])
    g = lambda d: {"n": int(len(d)), "win_rate": round(float((d["r"] > 0).mean()), 3) if len(d) else None,
                   "avg_r": round(float(d["r"].mean()), 3) if len(d) else None}
    reason = allr["why_not"].str.split(":").str[0].replace("", "alerted")
    return {"setups": g(allr), "alerted": g(allr[allr["alerted"].astype(str) == "1"]),
            "not_alerted": g(allr[allr["alerted"].astype(str) != "1"]),
            "by_reason": {k: g(v) for k, v in allr.groupby(reason)},
            "long": g(allr[allr["side"].astype(str) == "1"]), "short": g(allr[allr["side"].astype(str) == "-1"]),
            "days": int(allr["entry_utc"].str[:10].nunique()), "new_tonight": len(rows),
            "price_moved_before_fill": n_all - len(allr)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-synthetic", action="store_true", help="for testing only")
    a = ap.parse_args()
    os.makedirs(E.MODEL_DIR, exist_ok=True)

    df = load(a.include_synthetic)
    metrics = {
        "trained_utc": E.iso(E.utc_now()), "label_horizon": E.LABEL_HORIZON,
        "move_threshold_pct": E.MOVE_THRESHOLD_PCT, "n_real_labelled": int(len(df)),
        "includes_synthetic": bool(a.include_synthetic), "trusted": False,
        "features": E.MODEL_FEATURES,
    }
    if len(df):
        metrics["label_counts"] = df["label"].value_counts().to_dict()
        metrics["price_resolution_counts"] = df["price_resolution"].value_counts().to_dict()
        metrics["what_the_data_says"] = describe(df)
        metrics["source_stats"], metrics["source_weights"] = source_stats(df)
    metrics["live"] = live_stats()
    try:
        metrics["shadow"] = shadow_trades()
    except Exception as e:  # never block training on this
        log.warning("shadow trades: %s", e)
        metrics["shadow"] = {"error": str(e)}

    tr, va, te = chrono_split(df) if len(df) else (df, df, df)
    if len(tr) < 50 or tr["label"].nunique() < 2 or len(va) < 10 or len(te) < 10:
        metrics["status"] = f"not enough real labelled signals to train ({len(df)}); scanner runs rules-only"
        _write(metrics, None)
        log.info(metrics["status"])
        return 0

    clf = fit(tr)
    from sklearn.metrics import roc_auc_score

    pv, pt = p_big(clf, va), p_big(clf, te)
    yv, yt = va["big"].values, te["big"].values
    base_v = yv.mean()
    # threshold: Chase wants a few calls a day, not hundreds a week. Live alerts
    # only go out in market hours, so budget on in-hours validation signals:
    # the lowest threshold that keeps them at or under ALERTS_PER_DAY.
    inh_v = (va["in_market_hours"].astype(str) == "1").values
    days_v = max((va["t"].max() - va["t"].min()).days * 5 / 7, 1)
    thr = 0.95
    for cand in np.arange(0.30, 0.995, 0.005):
        if ((pv >= cand) & inh_v).sum() / days_v <= ALERTS_PER_DAY:
            thr = float(cand)
            break
    prec, rec, tp, fp = pr_at(yt, pt, thr)
    weeks = max((te["t"].max() - te["t"].min()).days / 7, 1 / 7)
    base_t = float(yt.mean())
    auc = float(roc_auc_score(yt, pt)) if 0 < yt.sum() < len(yt) else None
    dir_ok = None
    if tp:
        hit = te[(pt >= thr) & (yt == 1)]
        proba = clf.predict_proba(E.feature_matrix(hit).values)
        cls = list(clf.classes_)
        pred_dir = np.where(proba[:, cls.index("up")] >= proba[:, cls.index("down")], "up", "down") if {"up", "down"} <= set(cls) else None
        dir_ok = None if pred_dir is None else round(float((pred_dir == hit["label"].values).mean()), 3)

    trusted = bool(len(te) >= MIN_TEST and yt.sum() >= MIN_TEST_MOVES and auc is not None
                   and auc >= 0.55 and prec >= base_t * LIFT_NEEDED and tp >= 5)
    metrics.update({
        "status": "trained",
        "trusted": trusted,
        "split": {"train": [str(tr["t"].min()), str(tr["t"].max()), len(tr)],
                  "validation": [str(va["t"].min()), str(va["t"].max()), len(va)],
                  "test": [str(te["t"].min()), str(te["t"].max()), len(te)]},
        "alert_threshold": round(thr, 3),
        "test_n": int(len(te)), "test_big_moves": int(yt.sum()),
        "test_base_rate": round(base_t, 3),
        "test_auc": None if auc is None else round(auc, 3),
        "test_precision": round(prec, 3), "test_recall": round(rec, 3),
        "test_alerts": tp + fp, "test_false_alerts": fp,
        "test_false_alerts_per_week": round(fp / weeks, 2),
        "test_direction_accuracy_on_hits": dir_ok,
        "validation_base_rate": round(float(base_v), 3),
    })
    te = te.assign(p=pt)
    try:
        inh_te = te["in_market_hours"].astype(str) == "1"
        # live rule: in hours, alert when p >= thr; overnight news is ranked at the
        # open and only the top OPEN_PICKS of that night are watched.
        night = te[~inh_te].assign(k=(te.loc[~inh_te, "t"].dt.tz_convert("America/New_York")
                                      + pd.Timedelta(hours=8)).dt.date)
        top_open = night.sort_values("p", ascending=False).groupby("k").head(OPEN_PICKS)
        flagged = pd.concat([te[inh_te & (te["p"] >= thr)], top_open.drop(columns="k")])
        # what alerts would have done: model-flagged signals in the untouched test period
        metrics["entry_backtest"] = entry_backtest(flagged)
        metrics["entry_backtest_all_signals"] = {k: v for k, v in entry_backtest(te).items() if k != "examples"}
    except Exception as e:
        log.warning("entry backtest failed: %s", e)
        metrics["entry_backtest"] = {"trades": 0, "error": str(e)}
    days_t = max((te["t"].max() - te["t"].min()).days * 5 / 7, 1)
    inh_t = te["in_market_hours"].astype(str) == "1"
    metrics["test_flagged_per_trading_day"] = round(len(te[te["p"] >= thr]) / days_t, 1)
    metrics["test_flagged_in_hours_per_trading_day"] = round(len(te[(te["p"] >= thr) & inh_t]) / days_t, 1)
    fi = te[(te["p"] >= thr) & inh_t]
    metrics["test_in_hours_precision"] = round(float(fi["big"].mean()), 3) if len(fi) else None
    metrics["test_in_hours_base_rate"] = round(float(te[inh_t]["big"].mean()), 3) if inh_t.any() else None
    coefs = clf[-1].coef_
    metrics["feature_weights"] = {c: {f: round(float(w), 3) for f, w in zip(E.MODEL_FEATURES, coefs[i])}
                                  for i, c in enumerate(clf.classes_)}
    # refit on everything for live use, keeping the test-chosen threshold
    final = fit(df)
    _write(metrics, {"clf": final, "features": E.MODEL_FEATURES})
    log.info("trained: trusted=%s auc=%s precision=%.3f base=%.3f", trusted, metrics["test_auc"], prec, base_t)
    return 0


def _write(metrics: dict, model) -> None:
    import joblib

    if model is not None:
        joblib.dump(model, E.MODEL_PKL)
    elif os.path.exists(E.MODEL_PKL):
        os.remove(E.MODEL_PKL)
    with open(E.METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)


if __name__ == "__main__":
    sys.exit(main())
