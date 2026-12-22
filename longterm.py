#!/usr/bin/env python3
"""
longterm.py - long-term growth picks. Separate from the day-trading scanner.

It posts ideas and keeps a simulated $10,000 tracking portfolio (dataset/longterm/),
so the picks can be judged against the S&P 500. With ALPACA_LT_API_KEY and
ALPACA_LT_SECRET_KEY set, it also mirrors that portfolio with fake-money orders in
its own Alpaca paper account. It refuses to trade in the scanner's account, where
the two could buy and short the same stock against each other.

  Growth checklist   12 yes/no checks from free SEC financials (companyfacts) and
                     Alpaca daily prices. Same code live and in the backtest, using
                     only filings already public on the date being scored.
  Insider buying     every Form 4 from SEC's daily index; a cluster is 3+ insiders
                     buying on the open market within 30 days. Information only:
                     tested on 2016-2026 filings, it did not work as a buy signal.
  Weekly summary     buy / trim / sell ideas with reasons, and results vs SPY.

The checklist idea follows growth screens such as xang1234/stock-screener, the
cluster idea follows Samie-mirghani/insider-cluster-watch, and the comparison
follows QuantStats reports. No code was copied from any of them.

Usage
  python longterm.py weekly   [--dry-run]   score everything, post the summary
  python longterm.py daily    [--dry-run]   update portfolio, scan Form 4s, alert on new clusters
  python longterm.py backtest [--start 2018-01-01]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests

import engine as E

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("longterm")

OUT = os.path.join(E.DATA_DIR, "longterm")
PORTFOLIO_JSON = os.path.join(OUT, "portfolio.json")
TRADES_CSV = os.path.join(OUT, "trades.csv")
EQUITY_CSV = os.path.join(OUT, "equity.csv")
WATCHLIST_CSV = os.path.join(OUT, "watchlist.csv")
INSIDER_CSV = os.path.join(OUT, "insider_buys.csv")
BACKTEST_JSON = os.path.join(OUT, "backtest.json")

SEC_UA = {"User-Agent": os.getenv("SEC_USER_AGENT", "EarlyNewsChecker research admin@example.invalid")}

# Rules. Chosen before the first backtest and not tuned to it.
START_CASH = 10_000.0
MAX_POSITIONS = 12
MAX_NEW_PER_WEEK = 3
MAX_PER_INDUSTRY = 4        # same 2-digit SIC code
BUY_SCORE = 9               # of 12
SELL_SCORE = 5
TRIM_ABOVE = 0.20           # trim a position that grows past 20% of the portfolio...
TRIM_TO = 0.12              # ...back to 12%
COOLDOWN_DAYS = 56          # no rebuy for 8 weeks after a sell
SLIPPAGE = 0.001            # each way
MIN_DOLLAR_VOLUME = 20e6    # 50-day average
MIN_PRICE = 5.0
MIN_SALES = 100e6           # trailing 12 months

CLUSTER_DAYS = 30
CLUSTER_INSIDERS = 3
CLUSTER_MIN_EACH = 10_000
CLUSTER_MIN_TOTAL = 250_000
CLUSTER_MIN_DOLLAR_VOLUME = 2e6


# ================================================================ SEC financials
_last_sec = 0.0


def sec_get(url: str, tries: int = 4) -> requests.Response:
    """SEC allows 10 requests a second; stay under 8."""
    global _last_sec
    time.sleep(max(0.0, _last_sec + 0.125 - time.time()))
    _last_sec = time.time()
    return E.http_get(url, headers=SEC_UA, tries=tries)


def companies() -> pd.DataFrame:
    """Main ticker of every NYSE/Nasdaq company, indexed by CIK."""
    js = sec_get("https://www.sec.gov/files/company_tickers_exchange.json").json()
    df = pd.DataFrame(js["data"], columns=js["fields"])
    df = df[df["exchange"].isin(["Nasdaq", "NYSE"])].drop_duplicates("cik")  # listed largest class first
    df["ticker"] = df["ticker"].str.replace("-", ".", regex=False)
    return df.set_index("cik")


SALES = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
         "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet"]
PROFIT = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
CASHFLOW = ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
CAPEX = ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]
SHARES = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
DEBT = ["LongTermDebt", "LongTermDebtNoncurrent", "ConvertibleDebtNoncurrent", "ConvertibleLongTermNotesPayable",
        "ConvertibleNotesPayableNoncurrent"]
TAGS = set(SALES + PROFIT + CASHFLOW + CAPEX + SHARES + DEBT)


def compact(js: dict) -> dict[str, list[tuple]]:
    """{tag: [(filed, start, end, value)]} sorted by filing date. Dates are ordinals."""
    out = {}
    for tag, body in (js.get("facts", {}).get("us-gaap") or {}).items():
        if tag not in TAGS:
            continue
        rows = []
        for unit, facts in body.get("units", {}).items():
            if unit not in ("USD", "shares"):
                continue
            for f in facts:
                if not f.get("form", "").startswith(("10-Q", "10-K")):
                    continue
                end = date.fromisoformat(f["end"]).toordinal()
                start = date.fromisoformat(f["start"]).toordinal() if f.get("start") else end
                rows.append((date.fromisoformat(f["filed"]).toordinal(), start, end, float(f["val"])))
        if rows:
            out[tag] = sorted(rows)
    return out


def load_facts(ciks) -> dict[int, dict]:
    """Financials of every listed company from SEC's nightly bulk file."""
    url = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
    out = {}
    with tempfile.TemporaryFile() as tmp:
        with requests.get(url, headers=SEC_UA, stream=True, timeout=120) as r:
            r.raise_for_status()
            for part in r.iter_content(1 << 20):
                tmp.write(part)
        with zipfile.ZipFile(tmp) as z:
            names = set(z.namelist())
            for cik in ciks:
                name = f"CIK{int(cik):010d}.json"
                if name in names:
                    facts = compact(json.loads(z.read(name)))
                    if any(t in facts for t in SALES):
                        out[int(cik)] = facts
    log.info("financials for %d companies", len(out))
    return out


def quarters(rows: list[tuple], asof: int) -> dict[int, float]:
    """{quarter end: value} as known on `asof`. Filings often give only year-to-date
    totals (and never a separate Q4), so quarters are also derived by subtraction."""
    known: dict[int, dict[int, float]] = {}
    for filed, start, end, val in rows:
        if filed > asof:
            break
        known.setdefault(start, {})[end] = val      # later filings overwrite: restatements
    out: dict[int, float] = {}
    for start, ends in known.items():
        prev_end, prev_val = start, 0.0
        for end in sorted(ends):
            if 80 <= end - prev_end <= 100:
                if end not in out or prev_end == start:   # a reported quarter beats a derived one
                    out[end] = ends[end] - prev_val
            prev_end, prev_val = end, ends[end]
    return out


def near(q: dict[int, float], end: int, tol: int = 12):
    return next((q[e] for e in sorted(q, key=lambda x: abs(x - end)) if abs(e - end) <= tol), None)


def ttm(q: dict[int, float], end: int):
    vals = [near(q, end - round(91.3 * i)) for i in range(4)]
    return None if any(v is None for v in vals) else sum(vals)


def growth(new, old):
    return None if new is None or old is None or old <= 0 else new / old - 1


def pick(facts: dict, tags: list[str], asof: int) -> dict[int, float]:
    """Companies switch tags over time: take the most current one, then the largest."""
    best, key = {}, None
    for tag in tags:
        q = quarters(facts.get(tag, []), asof)
        if not q:
            continue
        end = max(q)
        k = (end, ttm(q, end) or 0)
        if key is None or k[0] > key[0] + 12 or (abs(k[0] - key[0]) <= 12 and k[1] > key[1]):
            best, key = q, k
    return best


def fundamentals(facts: dict, asof: int) -> dict | None:
    sales = pick(facts, SALES, asof)
    if not sales:
        return None
    end = max(sales)
    if asof - end > 200:       # stale: stopped filing or late
        return None
    s_ttm = ttm(sales, end)
    if s_ttm is None or s_ttm < MIN_SALES:
        return None
    profit, cash, capex = (pick(facts, t, asof) for t in (PROFIT, CASHFLOW, CAPEX))
    ocf = ttm(cash, end)
    shares = share_growth = None
    for tag in SHARES:
        rows = [r for r in facts.get(tag, []) if r[0] <= asof and r[2] - r[1] <= 380]
        if rows:
            _, s0, e0, shares = max(rows, key=lambda r: (r[2], -(r[2] - r[1]), r[0]))
            old = [r for r in rows if abs(r[2] - (e0 - 365)) <= 12 and abs((r[2] - r[1]) - (e0 - s0)) <= 12]
            share_growth = growth(shares, old[-1][3]) if old else None
            break
    debt = 0.0
    for tag in DEBT:
        rows = [r for r in facts.get(tag, []) if r[0] <= asof and asof - r[2] <= 200]
        if rows:
            debt = max(debt, max(rows, key=lambda r: (r[2], r[0]))[3])
    return {
        "quarter_end": date.fromordinal(end).isoformat(), "sales_ttm": s_ttm,
        "sales_q": growth(sales[end], near(sales, end - 365)),
        "sales_q_prev": growth(near(sales, end - 91), near(sales, end - 456)),
        "sales_1y": growth(s_ttm, ttm(sales, end - 365)),
        "sales_1y_prev": growth(ttm(sales, end - 365), ttm(sales, end - 730)),
        "profit_ttm": ttm(profit, end), "profit_prev": ttm(profit, end - 365),
        "fcf_ttm": None if ocf is None else ocf - (ttm(capex, end) or 0.0), "ocf_ttm": ocf,
        "debt": debt, "shares": shares, "share_growth": share_growth,
    }


CHECKS = {
    "sales_q": "sales up 20%+ last quarter", "sales_1y": "sales up 15%+ over a year",
    "steady": "growth not slowing much", "sustained": "also grew 10%+ the year before",
    "profitable": "profitable", "profit_up": "profit up 15%+", "fcf": "generates free cash",
    "dilution": "share count under control", "debt": "manageable debt", "uptrend": "price in an uptrend",
    "leader": "beating the S&P 500 over 6 months", "valuation": "price under 15x sales",
}


def checklist(f: dict, p: dict) -> dict[str, bool]:
    """Missing data never counts as a pass."""
    ge = lambda x, y: x is not None and x >= y
    pt, pp = f["profit_ttm"], f["profit_prev"]
    ps = p["raw_close"] * f["shares"] / f["sales_ttm"] if f["shares"] and p["raw_close"] else None
    return {
        "sales_q": ge(f["sales_q"], 0.20), "sales_1y": ge(f["sales_1y"], 0.15),
        "steady": f["sales_q"] is not None and f["sales_q_prev"] is not None and f["sales_q"] > 0
        and f["sales_q"] >= 0.8 * f["sales_q_prev"],
        "sustained": ge(f["sales_1y_prev"], 0.10),
        "profitable": pt is not None and pt > 0,
        "profit_up": pt is not None and pp is not None and pt > 0 and (pp <= 0 or pt / pp >= 1.15),
        "fcf": f["fcf_ttm"] is not None and f["fcf_ttm"] > 0,
        "dilution": f["share_growth"] is not None and f["share_growth"] <= 0.03,
        "debt": f["debt"] == 0 or (f["ocf_ttm"] is not None and f["debt"] <= 4 * f["ocf_ttm"]),
        "uptrend": p["close"] > p["ma200"] and p["ma50"] > p["ma200"],
        "leader": p["rel6m"] > 0,
        # below 0.05x sales means the share count was filed in the wrong unit
        "valuation": ps is not None and 0.05 <= ps <= 15,
    }


# ================================================================ prices
def daily_bars(symbols: list[str], start: date, end: date, timeframe: str = "1Day",
               adjustment: str = "all") -> dict[str, pd.DataFrame]:
    """{field: dates x tickers}. 'all' adjusts for splits and dividends, so ratios are total returns."""
    h = E.alpaca_headers()
    if not h:
        raise SystemExit("ALPACA_API_KEY / ALPACA_SECRET_KEY are not set")
    # The free plan refuses the last 15 minutes of consolidated data.
    stop = min(datetime.combine(end + timedelta(days=1), datetime.min.time(), E.UTC),
               E.utc_now() - timedelta(minutes=20))
    parts, symbols = [], sorted(set(symbols))
    for i in range(0, len(symbols), 100):
        token = None
        while True:
            params = {"symbols": ",".join(symbols[i:i + 100]), "timeframe": timeframe, "start": start.isoformat(),
                      "end": E.iso(stop), "limit": 10000, "adjustment": adjustment, "feed": "sip"}
            if token:
                params["page_token"] = token
            js = E.http_get(f"{E.ALPACA_DATA}/v2/stocks/bars", params=params, headers=h, tries=5).json()
            for t, rows in (js.get("bars") or {}).items():
                parts.append(pd.DataFrame({"t": [r["t"][:10] for r in rows], "s": t,
                                           "o": np.array([r["o"] for r in rows], "float32"),
                                           "c": np.array([r["c"] for r in rows], "float32"),
                                           "v": np.array([r["v"] for r in rows], "float32")}))
            token = js.get("next_page_token")
            time.sleep(0.35)     # the scanner shares the 200-a-minute limit
            if not token:
                break
    if not parts:
        raise SystemExit("Alpaca returned no daily prices")
    df = pd.concat(parts)
    df["t"], df["s"] = pd.to_datetime(df["t"]).dt.date, df["s"].astype("category")
    df = df.drop_duplicates(["t", "s"], keep="last").set_index(["t", "s"])
    return {name: df[col].unstack().sort_index() for name, col in (("open", "o"), ("close", "c"), ("volume", "v"))}


class Prices:
    def __init__(self, symbols: list[str], start: date, end: date):
        symbols = list(symbols) + ["SPY", "QQQ"]
        b = daily_bars(symbols, start, end)
        spy_days = b["close"]["SPY"].dropna().index
        self.open, self.close = b["open"].reindex(spy_days), b["close"].reindex(spy_days)
        filled = self.close.ffill(limit=5)
        self.ma50, self.ma200 = filled.rolling(50).mean(), filled.rolling(200).mean()
        self.dollars = (self.close * b["volume"].reindex(spy_days)).rolling(50, min_periods=40).mean()
        six = filled / filled.shift(126) - 1
        self.rel6m = six.sub(six["SPY"], axis=0)
        # Unadjusted prices, for market value against the share count as filed.
        # A weekly bar is dated Monday, so only finished weeks are used.
        raw = daily_bars(symbols, max(start, end - timedelta(days=30)) if (end - start).days < 500 else start,
                         end, "1Week", "raw")["close"]
        raw.index = [d + timedelta(days=4) for d in raw.index]
        self.raw = raw.sort_index().ffill(limit=2)

    def at(self, day: date) -> pd.DataFrame:
        raw = self.raw.loc[:day]
        df = pd.DataFrame({"close": self.close.loc[day], "ma50": self.ma50.loc[day], "ma200": self.ma200.loc[day],
                           "dollars": self.dollars.loc[day], "rel6m": self.rel6m.loc[day],
                           "raw_close": raw.iloc[-1] if len(raw) else np.nan})
        return df.dropna(subset=["close", "ma200", "dollars", "rel6m"])


# ================================================================ scoring
class Scorer:
    def __init__(self, comp: pd.DataFrame, facts: dict[int, dict]):
        self.comp, self.facts = comp, facts
        self.cik = {comp.at[c, "ticker"]: c for c in facts}
        self.filed = {c: np.unique([r[0] for rows in f.values() for r in rows]) for c, f in facts.items()}
        self.cache: dict[tuple, dict | None] = {}
        self.sic_cache: dict[int, int] = {}

    def fundamentals(self, cik: int, asof: int):
        n = int(np.searchsorted(self.filed[cik], asof, side="right"))
        if (cik, n) not in self.cache:
            self.cache[cik, n] = fundamentals(self.facts[cik], asof)
        f = self.cache[cik, n]
        if f and asof - date.fromisoformat(f["quarter_end"]).toordinal() > 200:
            return None
        return f

    def sic(self, ticker: str) -> int:
        c = self.cik[ticker]
        if c not in self.sic_cache:
            js = sec_get(f"https://data.sec.gov/submissions/CIK{int(c):010d}.json").json()
            self.sic_cache[c] = int(js.get("sic") or 0)
        return self.sic_cache[c]

    def score(self, day: date, px: Prices, held=()) -> pd.DataFrame:
        table = px.at(day)
        rows = []
        for t, p in zip(table.index, table.to_dict("records")):
            if t not in self.cik or (t not in held and (p["dollars"] < MIN_DOLLAR_VOLUME or p["close"] < MIN_PRICE)):
                continue
            # A filing dated `day` may arrive after the close; decisions trade at the next open.
            f = self.fundamentals(self.cik[t], day.toordinal())
            if f:
                checks = checklist(f, p)
                rows.append({"ticker": t, "score": sum(checks.values()), **p, **f, "checks": checks})
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["rank"] = df["score"] + df["rel6m"].rank(pct=True) * 0.999
        return df.sort_values("rank", ascending=False).set_index("ticker")


def decide(day: date, scored: pd.DataFrame, pf: "Portfolio", scorer: Scorer) -> list[dict]:
    """This week's orders, filled at the next session's open."""
    orders, total = [], pf.total()
    for t, pos in pf.pos.items():
        if t not in scored.index:
            orders.append({"ticker": t, "side": "sell", "why": "no current financials or prices"})
            continue
        r = scored.loc[t]
        if r["score"] <= SELL_SCORE:
            orders.append({"ticker": t, "side": "sell", "why": f"checklist fell to {r['score']}/12"})
        elif r["sales_q"] is None or np.isnan(r["sales_q"]) or r["sales_q"] < 0.05:
            orders.append({"ticker": t, "side": "sell", "why": "sales growth has stalled"})
        elif r["close"] < 0.95 * r["ma200"]:
            orders.append({"ticker": t, "side": "sell", "why": "price broke 5% below its 200-day average"})
        elif pos["value"] > TRIM_ABOVE * total:
            orders.append({"ticker": t, "side": "trim", "fraction": 1 - TRIM_TO * total / pos["value"],
                           "why": f"grew to {pos['value'] / total:.0%} of the portfolio"})
    leaving = {o["ticker"] for o in orders if o["side"] == "sell"}
    keep = [t for t in pf.pos if t not in leaving]
    industries = [scorer.sic(t) // 100 for t in keep]
    slots = min(MAX_NEW_PER_WEEK, MAX_POSITIONS - len(keep))
    for t, r in scored.iterrows():
        if slots <= 0 or r["score"] < BUY_SCORE:
            break
        last = pf.sold.get(t)
        if t in pf.pos or not r["checks"]["uptrend"] or not r["checks"]["sales_1y"] or (
                last and (day - date.fromisoformat(last)).days < COOLDOWN_DAYS):
            continue
        sic = scorer.sic(t)
        if 6000 <= sic < 6800 or industries.count(sic // 100) >= MAX_PER_INDUSTRY:
            continue             # banks, insurers and REITs don't fit a sales-growth checklist
        orders.append({"ticker": t, "side": "buy", "why": f"checklist {r['score']}/12"})
        industries.append(sic // 100)
        slots -= 1
    return orders


# ================================================================ simulated portfolio
class Portfolio:
    """Positions are carried by value and moved by adjusted returns, so splits and
    dividends are handled and SPY is measured the same way."""

    def __init__(self, state: dict | None = None):
        s = state or {}
        self.cash = s.get("cash", START_CASH)
        self.pos: dict[str, dict] = s.get("positions", {})
        self.pending: list[dict] = s.get("pending", [])
        self.sold: dict[str, str] = s.get("sold", {})
        self.marked = s.get("marked")
        self.trades: list[dict] = []

    def state(self) -> dict:
        return {"cash": round(self.cash, 2), "positions": self.pos, "pending": self.pending,
                "sold": self.sold, "marked": self.marked}

    def total(self) -> float:
        return self.cash + sum(p["value"] for p in self.pos.values())

    def step(self, day: date, prev: date, px_open: pd.DataFrame, px_close: pd.DataFrame) -> None:
        """One session: orders at the open, then everything marked at the close."""
        def ret(t, a, b):
            return float(b / a) if a and b and np.isfinite(a) and np.isfinite(b) else 1.0

        o, c, c0 = px_open.loc[day], px_close.loc[day], px_close.loc[prev]
        waiting = []
        opening = {t: p["value"] * ret(t, c0.get(t), o.get(t)) for t, p in self.pos.items()}
        for order in sorted(self.pending, key=lambda x: x["side"] == "buy"):   # sells fund buys
            t = order["ticker"]
            price = o.get(t)
            if price is None or not np.isfinite(price):
                order["tries"] = order.get("tries", 0) + 1
                if order["side"] != "buy" and order["tries"] >= 10 and t in self.pos:   # delisted: last price
                    self._sell(t, 1.0, self.pos[t]["value"], day, float("nan"), order["why"] + "; no longer trading")
                    opening.pop(t, None)
                elif order["side"] != "buy" or order["tries"] < 3:
                    waiting.append(order)
                continue
            if order["side"] == "buy":
                spend = min(self.cash, (self.cash + sum(opening.values())) / MAX_POSITIONS)
                if spend < 100 or t in self.pos:
                    continue
                self.cash -= spend
                got = spend * (1 - SLIPPAGE)
                self.pos[t] = {"value": got * ret(t, price, c.get(t)), "cost": spend, "opened": day.isoformat(),
                               "entry": round(float(price), 2)}
                self._log(day, t, "buy", price, spend, None, order["why"])
            elif t in self.pos:
                frac = 1.0 if order["side"] == "sell" else order["fraction"]
                self._sell(t, frac, opening[t], day, price, order["why"])
                opening[t] = opening[t] * (1 - frac)
                if frac < 1:
                    self.pos[t]["value"] = opening[t] * ret(t, price, c.get(t))
                    self.pos[t]["done"] = True
                else:
                    opening.pop(t)
        for t, p in self.pos.items():
            if p["opened"] != day.isoformat() and not p.pop("done", False):
                p["value"] *= ret(t, c0.get(t), c.get(t))
        self.pending, self.marked = waiting, day.isoformat()

    def _sell(self, t, frac, value, day, price, why):
        p = self.pos[t]
        got, cost = value * frac * (1 - SLIPPAGE), p["cost"] * frac
        self.cash += got
        self._log(day, t, "sell" if frac == 1 else "trim", price, got, got / cost - 1, why)
        if frac == 1:
            del self.pos[t]
            self.sold[t] = day.isoformat()
        else:
            p["cost"] -= cost

    def _log(self, day, t, side, price, usd, gain, why):
        self.trades.append({"date": day.isoformat(), "ticker": t, "side": side, "price": round(float(price), 2),
                            "usd": round(usd, 2), "gain_pct": "" if gain is None else round(gain * 100, 1), "why": why})


def performance(equity: pd.Series, bench: pd.Series | None = None) -> dict:
    """The core numbers of a QuantStats report."""
    equity = equity.astype(float)
    bench = None if bench is None else bench.astype(float)
    r = equity.pct_change().dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    out = {"total_pct": round((equity.iloc[-1] / equity.iloc[0] - 1) * 100, 1),
           "max_drawdown_pct": round((equity / equity.cummax() - 1).min() * 100, 1)}
    if years >= 0.5 and r.std() > 0:
        out["per_year_pct"] = round(((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) * 100, 1)
        out["volatility_pct"] = round(r.std() * 252 ** 0.5 * 100, 1)
        out["sharpe"] = round(r.mean() / r.std() * 252 ** 0.5, 2)
        if bench is not None:
            b = bench.pct_change().dropna().reindex(r.index)
            out["beta"] = round(r.cov(b) / b.var(), 2)
    return out


# ================================================================ Alpaca paper account
PAPER_API = "https://paper-api.alpaca.markets/v2"      # fake money only; there is no live-trading path


class Broker:
    """Mirrors the simulated portfolio in a paper account used for nothing else."""

    def __init__(self):
        k, s = (os.getenv(n, "").strip() for n in ("ALPACA_LT_API_KEY", "ALPACA_LT_SECRET_KEY"))
        self.headers = {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s} if k and s else None

    def __bool__(self):
        return self.headers is not None

    def req(self, method: str, path: str, headers: dict | None = None, **kw):
        r = requests.request(method, PAPER_API + path, headers=headers or self.headers, timeout=20, **kw)
        if r.status_code >= 300:
            raise RuntimeError(f"Alpaca {method} {path}: HTTP {r.status_code} {r.text[:200]}")
        return r.json()

    def equity(self) -> float:
        return float(self.req("GET", "/account")["equity"])

    def sync(self, day: date, pf: Portfolio, prices: pd.Series, state: dict, dry_run: bool) -> list[str]:
        """Place this week's orders. Compares holdings rather than replaying orders, so
        a rejected order, or an account connected later, catches up by itself.
        Orders sent while the market is closed fill at the next open."""
        acct = self.req("GET", "/account")
        scanner = E.alpaca_headers()
        if scanner and self.req("GET", "/account", scanner)["id"] == acct["id"]:
            raise RuntimeError("ALPACA_LT keys belong to the scanner's account; no long-term orders placed")
        mine = state.setdefault("alpaca", {"start": day.isoformat(), "start_equity": float(acct["equity"]), "bought": []})
        held = {p["symbol"]: float(p["qty"]) for p in self.req("GET", "/positions")}
        leaving = {o["ticker"] for o in pf.pending if o["side"] == "sell"}
        want = [t for t in pf.pos if t not in leaving] + [o["ticker"] for o in pf.pending if o["side"] == "buy"]
        orders = [(t, "sell", {"qty": str(held[t])}) for t in mine["bought"] if t in held and t not in want]
        orders += [(o["ticker"], "sell", {"qty": f"{held[o['ticker']] * o['fraction']:.6f}"})
                   for o in pf.pending if o["side"] == "trim" and o["ticker"] in held]
        for t in want:
            if t not in held:
                orders.append((t, "buy", {"notional": f"{float(acct['equity']) / MAX_POSITIONS:.2f}"}))
        lines = []
        for t, side, size in orders:
            if dry_run:
                lines.append(f"{side} {t} (dry run)")
                continue
            try:
                if "notional" in size and not self.req("GET", f"/assets/{t}").get("fractionable"):
                    size = {"qty": str(int(float(size["notional"]) / float(prices[t])))}
                self.req("POST", "/orders", json={"symbol": t, "side": side, "type": "market", "time_in_force": "day",
                                                  "client_order_id": f"lt-{day}-{side}-{t}", **size})
                lines.append(f"{side} {t}")
            except RuntimeError as e:
                if "client_order_id must be unique" in str(e):      # a re-run of the same week
                    continue
                log.error("%s", e)
                lines.append(f"{side} {t} was REJECTED")
                continue
            if side == "buy" and t not in mine["bought"]:
                mine["bought"].append(t)
        return lines


# ================================================================ backtest
def backtest(start: date) -> dict:
    comp = companies()
    facts = load_facts(comp.index)
    scorer = Scorer(comp, facts)
    end = E.utc_now().astimezone(E.ET).date() - timedelta(days=1)
    px = Prices(list(scorer.cik), start - timedelta(days=330), end)
    days = [d for d in px.close.index if d >= start]
    pf, equity, universe = Portfolio(), {}, {}
    uni_value, members = 1.0, []
    rets = px.close.pct_change(fill_method=None)
    for i, d in enumerate(days):
        if i:
            pf.step(d, days[i - 1], px.open, px.close)
            if len(members):
                uni_value *= 1 + float(np.nan_to_num(rets.loc[d, members].clip(-0.95, 3).mean()))
        equity[d], universe[d] = pf.total(), uni_value
        if i + 1 == len(days) or days[i + 1].isocalendar()[1] != d.isocalendar()[1]:   # last session of the week
            scored = scorer.score(d, px, pf.pos)
            if len(scored):
                members = scored.index[(scored["dollars"] >= MIN_DOLLAR_VOLUME)]
                held = {o["ticker"] for o in pf.pending}
                pf.pending += [o for o in decide(d, scored, pf, scorer) if o["ticker"] not in held]
    eq = pd.Series(equity)
    lines = {"picks": eq, "sp500": px.close["SPY"].loc[days], "nasdaq100": px.close["QQQ"].loc[days],
             "average_stock": pd.Series(universe)}
    yearly = {}
    for name, s in lines.items():
        y = s.groupby([d.year for d in s.index]).last()
        y = pd.concat([pd.Series({y.index[0] - 1: s.iloc[0]}), y])
        yearly[name] = {int(k): round(v * 100, 1) for k, v in y.pct_change().dropna().items()}
    sells = [t for t in pf.trades if t["side"] == "sell"]
    return {"run_utc": E.iso(E.utc_now()), "start": str(days[0]), "end": str(days[-1]),
            "results": {k: performance(v, lines["sp500"]) for k, v in lines.items()}, "by_year": yearly,
            "buys": sum(t["side"] == "buy" for t in pf.trades), "sells": len(sells),
            "winning_sells_pct": round(100 * np.mean([t["gain_pct"] > 0 for t in sells]), 1) if sells else None,
            "average_stock_note": "equal weight of every stock the checklist could score that week",
            "limits": "Only companies still listed today are included, which flatters all stock lists "
                      "(picks and average_stock) against the index.",
            "open_positions": sorted(pf.pos), "trades": pf.trades}


# ================================================================ insider buying
INSIDER_FIELDS = ["accession", "filed", "traded", "ticker", "company", "owner_cik", "owner", "role", "usd", "price"]


def parse_form4(txt: str, accession: str, filed: str) -> dict | None:
    """Open-market purchases (code P) by an officer or director, or None."""
    m = re.search(r"<ownershipDocument>.*?</ownershipDocument>", txt, re.S)
    if not m or "<!DOCTYPE" in m.group() or "<!ENTITY" in m.group():
        return None
    x = ET.fromstring(m.group())
    get = lambda node, path: (node.findtext(path) or "").strip()
    yes = lambda v: v.lower() in ("1", "true")
    who = x.find("reportingOwner")
    if get(x, "documentType") != "4" or who is None:
        return None
    rel = "reportingOwnerRelationship/"
    officer, director = yes(get(who, rel + "isOfficer")), yes(get(who, rel + "isDirector"))
    if not (officer or director):        # funds that merely own 10% are not insiders in this sense
        return None
    usd = shares = 0.0
    traded = ""
    for tr in x.iterfind("nonDerivativeTable/nonDerivativeTransaction"):
        if get(tr, "transactionCoding/transactionCode") != "P":
            continue
        try:
            n = float(get(tr, "transactionAmounts/transactionShares/value"))
            p = float(get(tr, "transactionAmounts/transactionPricePerShare/value"))
        except ValueError:
            continue
        usd, shares = usd + n * p, shares + n
        traded = max(traded, get(tr, "transactionDate/value")[:10])
    ticker = get(x, "issuer/issuerTradingSymbol").upper().replace("-", ".")
    if usd <= 0 or not re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", ticker):
        return None
    return {"accession": accession, "filed": filed, "traded": traded, "ticker": ticker,
            "company": get(x, "issuer/issuerName"), "owner_cik": get(who, "reportingOwnerId/rptOwnerCik"),
            "owner": get(who, "reportingOwnerId/rptOwnerName"),
            "role": get(who, rel + "officerTitle") or ("Director" if director else "Officer"),
            "usd": round(usd), "price": round(usd / shares, 4)}


def scan_insiders(state: dict, today: date) -> int:
    """Read every Form 4 filed since the last scan (first run: the past 30 days)."""
    first = date.fromisoformat(state["insiders_through"]) + timedelta(days=1) if state.get("insiders_through") \
        else today - timedelta(days=CLUSTER_DAYS)
    added = 0
    for n in range((today - first).days + 1):
        d = first + timedelta(days=n)
        if d.weekday() >= 5:
            continue
        url = f"https://www.sec.gov/Archives/edgar/daily-index/{d.year}/QTR{(d.month + 2) // 3}/form.{d:%Y%m%d}.idx"
        try:
            idx = sec_get(url, tries=2).text
        except RuntimeError as e:
            # SEC answers 403/404 for holidays and for an index not published yet.
            if (today - d).days >= 4 and re.search("HTTP 40[34]", str(e)):
                continue
            log.info("no Form 4 index for %s yet", d)
            break
        paths = sorted({m.group(1) for m in re.finditer(r"^4\s.*?(edgar/data/\S+\.txt)\s*$", idx, re.M)},
                       key=lambda p: p.rsplit("/", 1)[1])
        rows, seen, failed = [], set(), 0
        for p in paths:                  # each filing is listed under issuer and owner
            acc = p.rsplit("/", 1)[1][:-4]
            if acc in seen:
                continue
            seen.add(acc)
            try:
                row = parse_form4(sec_get(f"https://www.sec.gov/Archives/{p}").text, acc, d.isoformat())
            except (RuntimeError, ET.ParseError) as e:
                failed += 1
                log.warning("Form 4 %s: %s", acc, e)
                continue
            if row:
                rows.append(row)
        if failed > 0.05 * max(len(seen), 1):
            log.error("%d of %d Form 4s failed on %s; will retry that day next run", failed, len(seen), d)
            break
        added += E.append_rows(INSIDER_CSV, INSIDER_FIELDS, rows, key="accession")
        state["insiders_through"] = d.isoformat()
        log.info("%s: %d Form 4s, %d open-market buys", d, len(seen), len(rows))
    return added


def clusters(today: date) -> list[dict]:
    """Stocks with a cluster of insider buying, biggest first, leaving out those too thin to trade."""
    df = E.read_csv(INSIDER_CSV, INSIDER_FIELDS)
    if df.empty:
        return []
    df["usd"], df["price"] = df["usd"].astype(float), df["price"].astype(float)
    df = df[(df["traded"] >= (today - timedelta(days=CLUSTER_DAYS)).isoformat()) & (df["traded"] <= today.isoformat())]
    # Several people from one fund can each report the same purchase.
    df = df.drop_duplicates(["ticker", "traded", "usd"])
    groups = {t: g for t, g in df.groupby("ticker") if g["owner_cik"].nunique() >= CLUSTER_INSIDERS}
    if not groups:
        return []
    b = daily_bars(list(groups), today - timedelta(days=45), today)
    closes, dollars = b["close"].ffill().iloc[-1], (b["close"] * b["volume"]).mean()
    out = []
    for t, g in groups.items():
        close = closes.get(t, 0)
        if not (close >= MIN_PRICE and dollars.get(t, 0) >= CLUSTER_MIN_DOLLAR_VOLUME):
            continue
        # Some filers enter a total, or a foreign currency, as the share price.
        g = g[g["price"].between(close / 2, close * 2)]
        by = g.groupby("owner_cik")["usd"].sum()
        by = by[by >= CLUSTER_MIN_EACH]
        g = g[g["owner_cik"].isin(by.index)]
        if len(by) < CLUSTER_INSIDERS or by.sum() < CLUSTER_MIN_TOTAL:
            continue
        # Everyone paying the same price means a share offering, not open-market conviction.
        if g["price"].round(2).nunique() == 1:
            continue
        top = g.sort_values("usd", ascending=False).drop_duplicates("owner_cik")
        roles = top["role"].str.replace(r"(?i)^see remarks?.*", "Officer", regex=True).str[:30]
        out.append({"ticker": t, "company": g["company"].iloc[-1], "insiders": len(by), "usd": by.sum(),
                    "last": g["traded"].max(), "roles": list(dict.fromkeys(roles))[:3]})
    return sorted(out, key=lambda c: -c["usd"])


# ================================================================ Discord
def money(x: float) -> str:
    return f"${x / 1e9:.1f}B" if x >= 1e9 else f"${x / 1e6:.1f}M" if x >= 1e6 else f"${x / 1e3:.0f}k"


def cluster_line(c: dict) -> str:
    return (f"**{c['ticker']}** ({c['company'].title()}): {c['insiders']} insiders bought {money(c['usd'])} "
            f"in {CLUSTER_DAYS} days ({', '.join(c['roles'])}), latest {c['last']}")


def reasons(r) -> str:
    bits = [f"sales +{r['sales_q']:.0%} last quarter"]
    if r["checks"]["profit_up"]:
        bits.append("turned profitable" if r["profit_prev"] <= 0 else f"profit +{r['profit_ttm'] / r['profit_prev'] - 1:.0%}")
    if r["checks"]["fcf"]:
        bits.append(f"{money(r['fcf_ttm'])} free cash flow")
    bits.append(f"{abs(r['rel6m']) * 100:.0f} points {'ahead of' if r['rel6m'] > 0 else 'behind'} the S&P 500 over 6 months")
    missed = [CHECKS[k] for k, ok in r["checks"].items() if not ok]
    return ", ".join(bits) + (f". Misses: {'; '.join(missed)}" if missed else "")


def versus(eq: pd.DataFrame) -> str:
    p, s = (performance(eq[c]) for c in ("portfolio", "sp500"))
    txt = (f"Since {eq.index[0]}: picks {p['total_pct']:+.1f}%, S&P 500 {s['total_pct']:+.1f}%. "
           f"Worst drop: {p['max_drawdown_pct']:.1f}% vs {s['max_drawdown_pct']:.1f}%.")
    return txt + (f" Sharpe {p['sharpe']} vs {s['sharpe']}." if "sharpe" in p and "sharpe" in s else "")


def alpaca_lines(broker: Broker, state: dict, placed: list[str]) -> list[str]:
    if not broker or "alpaca" not in state:
        return placed
    a, spy = state["alpaca"], equity_frame()["sp500"].loc[date.fromisoformat(state["alpaca"]["start"]):]
    try:
        now = broker.equity()
    except (RuntimeError, requests.RequestException):
        return placed
    out = [f"${now:,.0f}, {now / a['start_equity'] - 1:+.1%} since {a['start']}"
           + (f" (S&P 500 {spy.iloc[-1] / spy.iloc[0] - 1:+.1%})" if len(spy) > 1 else "")]
    return out + ([f"Orders for the next open: {', '.join(placed)}"] if placed else [])


def backtest_line() -> str:
    try:
        with open(BACKTEST_JSON, encoding="utf-8") as f:
            b = json.load(f)
        r = b["results"]
        return (f"Backtest {b['start'][:4]}-{b['end'][:4]}, per year: picks {r['picks']['per_year_pct']:+.1f}%, "
                f"S&P 500 {r['sp500']['per_year_pct']:+.1f}%, average stock {r['average_stock']['per_year_pct']:+.1f}%. "
                "Flattering: it only includes companies still listed today.")
    except (OSError, KeyError, ValueError):
        return "No backtest available."


def post(title: str, sections: list[tuple[str, list[str]]], dry_run: bool) -> bool:
    body = "\n\n".join(f"**{head}**\n" + "\n".join(lines) for head, lines in sections if lines)[:3900]
    if dry_run:
        print(f"[dry run, not posted]\n# {title}\n{body}")
        summary = os.getenv("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as f:
                f.write(f"### {title} (dry run, not posted)\n\n{body}\n")
        return True
    hook = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not hook:
        log.error("DISCORD_WEBHOOK_URL not set; not sent: %s", title)
        return False
    r = requests.post(hook, timeout=20, json={"allowed_mentions": {"parse": []}, "embeds": [{
        "title": title, "description": body, "color": 0x2B6CB0,
        "footer": {"text": "Long-term ideas | fake money only | not financial advice"}}]})
    if r.status_code >= 300:
        log.error("Discord HTTP %s: %s", r.status_code, r.text[:300])
    return r.status_code < 300


# ================================================================ live runs
def load() -> dict:
    try:
        with open(PORTFOLIO_JSON, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def save(state: dict) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(PORTFOLIO_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, sort_keys=True, default=float)


def equity_frame() -> pd.DataFrame:
    df = pd.read_csv(EQUITY_CSV) if os.path.exists(EQUITY_CSV) else pd.DataFrame(columns=["date", "portfolio", "sp500"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.set_index("date")


def finished_day() -> date:
    """Latest date whose session (if any) is over."""
    now = E.utc_now().astimezone(E.ET)
    return now.date() if now.hour >= 17 else now.date() - timedelta(days=1)


def update_portfolio(state: dict) -> Portfolio:
    """Fill waiting orders and mark every finished session since the last update."""
    pf, last = Portfolio(state), finished_day()
    if pf.marked and date.fromisoformat(pf.marked) < last:
        prev = date.fromisoformat(pf.marked)
        b = daily_bars([*pf.pos, *(o["ticker"] for o in pf.pending), "SPY"], prev - timedelta(days=5), last)
        days = [d for d in b["close"]["SPY"].dropna().index]
        close, eq = b["close"].reindex(days).ffill(), equity_frame()
        rows = []
        level = float(eq["sp500"].iloc[-1])
        for a, d in zip(days, days[1:]):
            if d <= prev:
                continue
            pf.step(d, a, b["open"], close)
            level *= float(close.at[d, "SPY"] / close.at[a, "SPY"])
            rows.append({"date": d.isoformat(), "portfolio": round(pf.total(), 2), "sp500": round(level, 2)})
        E.append_rows(EQUITY_CSV, ["date", "portfolio", "sp500"], rows, key="date")
        E.append_rows(TRADES_CSV, ["date", "ticker", "side", "price", "usd", "gain_pct", "why"], pf.trades)
    state.update(pf.state())
    return pf


def daily(dry_run: bool) -> None:
    state = load()
    update_portfolio(state)
    today = finished_day()
    first_scan = not state.get("insiders_through")
    scan_insiders(state, today)
    told = {t: d for t, d in state.get("cluster_alerts", {}).items()
            if (today - date.fromisoformat(d)).days < CLUSTER_DAYS}
    new = [c for c in clusters(today) if c["ticker"] not in told]
    if new and not first_scan:           # the first scan's backlog waits for the weekly summary
        new = new[:3]
        if not post("Insider buying", [("Information only, not a buy signal", [cluster_line(c) for c in new])], dry_run):
            raise SystemExit("Discord post failed")
    told.update({c["ticker"]: today.isoformat() for c in new})
    state["cluster_alerts"] = told
    save(state)


def weekly(dry_run: bool) -> None:
    state = load()
    pf = update_portfolio(state)
    today = finished_day()
    comp = companies()
    scorer = Scorer(comp, load_facts(comp.index))
    px = Prices(list(scorer.cik), today - timedelta(days=330), today)
    day = px.close.index[-1]
    if not pf.marked:
        pf.marked = day.isoformat()
        E.append_rows(EQUITY_CSV, ["date", "portfolio", "sp500"],
                      [{"date": day.isoformat(), "portfolio": START_CASH, "sp500": START_CASH}], key="date")
    scored = scorer.score(day, px, pf.pos)
    if len(scored) < 500:
        raise SystemExit(f"only {len(scored)} stocks could be scored; data problem, nothing posted")
    pf.pending = decide(day, scored, pf, scorer)
    broker, placed = Broker(), []
    if broker:
        try:
            placed = broker.sync(day, pf, scored["close"], state, dry_run)
        except (RuntimeError, requests.RequestException) as e:
            log.error("Alpaca: %s", e)
            placed = ["Alpaca could not be reached or refused, so nothing was ordered. See the run log."]
    cl = clusters(today)
    insiders = {c["ticker"]: c for c in cl}

    def name(t):
        return f"**{t}** ({comp.at[scorer.cik[t], 'name'].title()})"

    buys = [f"{name(o['ticker'])} {scored.at[o['ticker'], 'score']}/12, near ${scored.at[o['ticker'], 'close']:.2f}: "
            f"{reasons(scored.loc[o['ticker']])}"
            for o in pf.pending if o["side"] == "buy"]
    cuts = [f"{o['side'].title()} **{o['ticker']}**" + (f" by {o['fraction']:.0%}" if o["side"] == "trim" else "")
            + f": {o['why']}" for o in pf.pending if o["side"] != "buy"]
    ordered = {o["ticker"] for o in pf.pending}
    top = scored[(scored["score"] >= BUY_SCORE) & ~scored.index.isin([*pf.pos, *ordered])]
    top = [t for t in top.index[:25] if not 6000 <= scorer.sic(t) < 6800]
    held = [f"{t} {p['value'] / p['cost'] - 1:+.0%}" for t, p in sorted(pf.pos.items(), key=lambda x: -x[1]["value"])]
    ok = post(f"Long-term picks, week of {day + timedelta(days=(7 - day.weekday()) % 7 or 7):%b %-d}", [
        ("Buy ideas (at the next open)", buys or ["None this week."]),
        ("Trim or sell", cuts or ["Nothing to change."]),
        ("Holding", [", ".join(held)] if held else []),
        ("Next on the watchlist", [", ".join(f"{t} {scored.at[t, 'score']}/12" for t in top[:8])] if top else []),
        ("Insider buying (information only, not a buy signal)", [cluster_line(c) for c in cl[:3]]),
        ("Tracking portfolio vs S&P 500", [versus(equity_frame()) if len(equity_frame()) > 1
                                           else "Starts with these picks: $10,000 simulated."]),
        ("Alpaca paper account", alpaca_lines(broker, state, placed)),
        ("How much to trust this", [backtest_line()]),
    ], dry_run)
    if not ok:
        raise SystemExit("Discord post failed")
    keep = scored[scored["score"] >= BUY_SCORE - 1].drop(columns=["checks", "raw_close", "rank"]).copy()
    keep.insert(0, "date", day.isoformat())
    keep["insiders_buying"] = keep.index.map(lambda t: insiders[t]["insiders"] if t in insiders else 0)
    os.makedirs(OUT, exist_ok=True)
    keep.round(4).to_csv(WATCHLIST_CSV)
    state.update(pf.state())
    save(state)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["weekly", "daily", "backtest"])
    ap.add_argument("--dry-run", action="store_true", help="print instead of posting to Discord")
    ap.add_argument("--start", default="2018-01-01", help="backtest start")
    a = ap.parse_args()
    if a.mode == "backtest":
        res = backtest(date.fromisoformat(a.start))
        os.makedirs(OUT, exist_ok=True)
        with open(BACKTEST_JSON, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=float)
        print(json.dumps({k: v for k, v in res.items() if k != "trades"}, indent=1, default=float))
    elif a.mode == "weekly":
        weekly(a.dry_run)
    else:
        daily(a.dry_run)


if __name__ == "__main__":
    main()
