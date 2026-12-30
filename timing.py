"""
timing.py - price-confirmed entry timing, adapted from NewsWave
(https://github.com/AskElira/newswave, MIT License, Copyright (c) 2026 AskElira).

Chatter or news decides WHAT to watch and which direction. Price decides WHEN:

  trigger -> volume surge (RVOL) -> impulse in the chatter's direction
          -> first pullback to the 9 EMA -> breakout of the pullback -> ENTRY

Stop: beyond the pullback's extreme (at least 0.75 ATR away).
Exit: 60-minute time stop if the trade is not up at least 0.5R, otherwise at
the close. The same entry rules are used live and in the backtest. Results are
scored with simulate_live, at prices the live scanner could really have got.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

BAR = timedelta(minutes=5)


@dataclass
class Params:
    rvol_min: float = 2.0            # bar volume vs typical 5m volume
    min_impulse_pct: float = 1.5     # move from the trigger price, in the chatter's direction
    impulse_max_bars: int = 3        # bars after the trigger to see volume + impulse
    ema_touch_tolerance_atr: float = 0.20
    pullback_max_bars: int = 4
    pullback_collapse_atr: float = 0.5
    breakout_buffer_atr: float = 0.05
    min_stop_atr: float = 0.75
    time_stop_minutes: int = 60
    time_stop_min_r: float = 0.5
    no_entry_after_et: str = "15:30"


@dataclass
class Setup:
    stage: str = "waiting_for_volume"   # ... -> entry | rejected
    reason: str = ""
    rvol: float | None = None
    impulse_pct: float | None = None
    pullback_high: float | None = None
    pullback_low: float | None = None
    entry_trigger: float | None = None
    entry_time: datetime | None = None
    entry_price: float | None = None
    stop: float | None = None
    atr: float | None = None
    notes: list[str] = field(default_factory=list)


def indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """bars: 5m OHLCV indexed by UTC bar start, regular hours only."""
    b = bars.copy()
    b["ema9"] = b["Close"].ewm(span=9, adjust=False).mean()
    prev = b["Close"].shift()
    tr = pd.concat([b["High"] - b["Low"], (b["High"] - prev).abs(), (b["Low"] - prev).abs()], axis=1).max(axis=1)
    b["atr14"] = tr.rolling(14, min_periods=5).mean()
    # typical volume for this time of day over the prior 5 sessions
    tod = b.index.tz_convert("America/New_York").strftime("%H:%M")
    b["tod"] = tod
    b["vol_base"] = b.groupby("tod")["Volume"].transform(lambda v: v.shift().rolling(5, min_periods=2).median())
    b["vol_base"] = b["vol_base"].fillna(b["Volume"].shift().rolling(60, min_periods=10).median())
    return b


def _cutoff_for(t, default_hm: str) -> str:
    """No-entry time for t's session: the default (15:30 ET), or 30 minutes before an
    early close (e.g. 12:30 ET on Dec 24) so a new trade isn't opened just to be flattened."""
    try:
        import engine as E
        sess = E.market_session_at(t.to_pydatetime())
    except Exception:
        return default_hm
    if sess is None:
        return default_hm
    early = (pd.Timestamp(sess[1]) - pd.Timedelta(minutes=30)).tz_convert("America/New_York").strftime("%H:%M")
    return min(default_hm, early)


def evaluate(bars: pd.DataFrame, trigger_time: datetime, ref_price: float, side: int,
             p: Params = Params()) -> Setup:
    """Run the state machine over completed 5m bars after `trigger_time`.
    side = +1 for long (bullish chatter), -1 for short (bearish)."""
    s = Setup()
    b = indicators(bars)
    after = b[b.index + BAR > pd.Timestamp(trigger_time)]
    ext = ref_price
    pb: list = []
    touched = False
    n = 0
    cutoff_hm = p.no_entry_after_et
    for t, bar in after.iterrows():
        n += 1
        fav = bar["High"] if side > 0 else bar["Low"]
        adv = bar["Low"] if side > 0 else bar["High"]
        atr, ema = bar["atr14"], bar["ema9"]
        if s.stage in ("waiting_for_volume", "waiting_for_impulse"):
            if side * (fav - ext) > 0:
                ext = fav
            s.impulse_pct = side * (ext - ref_price) / ref_price * 100
            rv = bar["Volume"] / bar["vol_base"] if bar["vol_base"] and bar["vol_base"] > 0 else None
            if s.stage == "waiting_for_volume" and rv is not None:
                s.rvol = max(s.rvol or 0, rv)
                if rv >= p.rvol_min:
                    s.stage = "waiting_for_impulse"
            if s.stage == "waiting_for_impulse" and s.impulse_pct >= p.min_impulse_pct:
                s.stage = "waiting_for_pullback"
                continue
            if n >= p.impulse_max_bars:
                s.stage, s.reason = "rejected", ("no_momentum" if s.stage == "waiting_for_impulse" else "no_volume")
                return s
            continue
        if not atr or np.isnan(atr) or np.isnan(ema):
            s.stage, s.reason = "rejected", "indicators_not_ready"
            return s
        s.atr = float(atr)
        if s.stage == "waiting_for_breakout":
            trig = s.entry_trigger
            if side * (fav - trig) > 0:  # breakout inside this bar
                et = t.tz_convert("America/New_York")
                if et.strftime("%H:%M") >= _cutoff_for(t, cutoff_hm):
                    s.stage, s.reason = "rejected", "too_late_in_day"
                    return s
                s.stage, s.entry_time, s.entry_price = "entry", t.to_pydatetime(), float(trig)
                raw_stop = s.pullback_low if side > 0 else s.pullback_high
                min_dist = p.min_stop_atr * s.atr
                s.stop = float(min(raw_stop, trig - min_dist) if side > 0 else max(raw_stop, trig + min_dist))
                return s
        if side * (adv - ref_price) <= 0:
            s.stage, s.reason = "rejected", "impulse_lost"
            return s
        if side * (bar["Close"] - ema) < -p.pullback_collapse_atr * atr:
            s.stage, s.reason = "rejected", "pullback_collapse"
            return s
        if side * (fav - ext) > 0 and not touched:
            ext = fav
            s.impulse_pct = side * (ext - ref_price) / ref_price * 100
            pb = []
            continue
        pb.append(bar)
        if len(pb) > p.pullback_max_bars:
            s.stage, s.reason = "rejected", "no_pullback"
            return s
        if not touched and side * adv <= side * ema + p.ema_touch_tolerance_atr * atr:
            touched = True
        if touched:
            s.pullback_high = float(max(x["High"] for x in pb))
            s.pullback_low = float(min(x["Low"] for x in pb))
            buf = p.breakout_buffer_atr * atr
            s.entry_trigger = s.pullback_high + buf if side > 0 else s.pullback_low - buf
            s.stage = "waiting_for_breakout"
    return s


def simulate_exit(bars: pd.DataFrame, s: Setup, side: int, session_close: datetime, p: Params = Params()) -> dict:
    """Walk 5m bars after entry: stop, 60-min time stop, else exit at the close."""
    risk = abs(s.entry_price - s.stop)
    after = bars[(bars.index > pd.Timestamp(s.entry_time)) & (bars.index < pd.Timestamp(session_close))]
    tstop = pd.Timestamp(s.entry_time) + timedelta(minutes=p.time_stop_minutes)
    for t, bar in after.iterrows():
        adv = bar["Low"] if side > 0 else bar["High"]
        if side * (adv - s.stop) <= 0:
            return {"exit": "stop", "exit_price": s.stop, "r": -1.0}
        if t + BAR >= tstop and t < tstop + BAR:
            r = side * (bar["Close"] - s.entry_price) / risk
            if r < p.time_stop_min_r:
                return {"exit": "time_stop", "exit_price": float(bar["Close"]), "r": round(float(r), 3)}
    if after.empty:
        return {"exit": "no_bars", "exit_price": None, "r": None}
    last = float(after["Close"].iloc[-1])
    return {"exit": "close", "exit_price": last, "r": round(side * (last - s.entry_price) / risk, 3)}


def simulate_live(m1: pd.DataFrame, s: Setup, side: int, session_close: datetime, p: Params = Params(),
                  delay_minutes: int = 2) -> dict:
    """What the live scanner could really have got, on 1-minute bars: a market order
    `delay_minutes` after the entry bar closes (skipped if past the stop or more than 1R away),
    then stop, 60-minute time stop, and out 5 minutes before the close. R uses the planned risk."""
    risk = abs(s.entry_price - s.stop)
    none = {"exit": "no_fill", "exit_price": None, "r": None, "fill": None}
    end = pd.Timestamp(session_close) - BAR
    b = m1[(m1.index >= pd.Timestamp(s.entry_time) + BAR + timedelta(minutes=delay_minutes)) &
           (m1.index < pd.Timestamp(session_close))]
    if risk <= 0 or b.empty or b.index[0] >= end:
        return none
    t0, fill = b.index[0], float(b["Open"].iloc[0])
    if side * (fill - s.stop) <= 0 or abs(fill - s.entry_price) > risk:
        return none
    out, checked = None, False
    for t, bar in b.iterrows():
        if t >= end:
            out = ("close", float(bar["Open"]))
            break
        if side * ((bar["Low"] if side > 0 else bar["High"]) - s.stop) <= 0:
            gapped = t > t0 and side * (bar["Open"] - s.stop) < 0   # opened past the stop: worse price
            out = ("stop", float(bar["Open"]) if gapped else s.stop)
            break
        if not checked and t - t0 >= timedelta(minutes=p.time_stop_minutes - 1):
            checked = True
            if side * (bar["Close"] - fill) / risk < p.time_stop_min_r:
                out = ("time_stop", float(bar["Close"]))
                break
    if out is None:
        out = ("close", float(b["Close"].iloc[-1]))
    return {"exit": out[0], "exit_price": out[1], "r": round(side * (out[1] - fill) / risk, 3), "fill": fill}


def evaluate_either(bars: pd.DataFrame, trigger_time: datetime, ref_price: float, p: Params = Params()):
    """Let price pick the direction: run the long and short machines and take
    whichever confirms an entry first. Returns (Setup, side) - side 0 if none.
    Our data showed headline/chatter sentiment calls the direction only ~50%
    of the time, while a volume-backed impulse is a direct read."""
    lo, sh = evaluate(bars, trigger_time, ref_price, +1, p), evaluate(bars, trigger_time, ref_price, -1, p)
    cands = [(x, sd) for x, sd in ((lo, 1), (sh, -1)) if x.stage == "entry"]
    if cands:
        return min(cands, key=lambda c: c[0].entry_time)
    pending = [(x, sd) for x, sd in ((lo, 1), (sh, -1)) if x.stage != "rejected"]
    if pending:
        return max(pending, key=lambda c: c[0].impulse_pct or 0)
    return lo, 0
