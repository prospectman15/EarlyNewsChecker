"""Collects filings and prices for study/PLAN.md. Writes study/insider.csv.gz and study/politician.csv.gz."""
import io, json, os, re, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine as E

SEC_UA = {"User-Agent": "EarlyNewsChecker research admin@example.invalid"}
WEB_UA = {"User-Agent": "EarlyNewsChecker research"}
HOLDS = [1, 5, 20, 60, 120, 250]
SYM = r"[A-Z]{1,5}(\.[A-Z])?"
TODAY = date.today()


def insiders():
    page = E.http_get("https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets", headers=SEC_UA).text
    links = sorted(set(re.findall(r'href="([^"]*?(\d{4})q(\d)_form345\.zip)"', page)), key=lambda m: m[1:])
    out = []
    for href, y, q in links:
        if int(y) < 2016:
            continue
        url = href if href.startswith("http") else "https://www.sec.gov" + href
        z = zipfile.ZipFile(io.BytesIO(E.http_get(url, headers=SEC_UA, timeout=180).content))
        def tab(name, cols):
            return pd.read_csv(z.open(name), sep="\t", dtype=str, usecols=cols, quoting=3, on_bad_lines="skip")
        s = tab("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERNAME", "ISSUERTRADINGSYMBOL"])
        o = tab("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"])
        t = tab("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                                       "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS"])
        t = t[(t.TRANS_CODE == "P") & (t.TRANS_ACQUIRED_DISP_CD == "A")].copy()
        for c in ("TRANS_SHARES", "TRANS_PRICEPERSHARE", "SHRS_OWND_FOLWNG_TRANS"):
            t[c] = pd.to_numeric(t[c], errors="coerce")
        t["usd"] = t.TRANS_SHARES * t.TRANS_PRICEPERSHARE
        t["traded"] = pd.to_datetime(t.TRANS_DATE, format="%d-%b-%Y", errors="coerce")
        g = t.groupby("ACCESSION_NUMBER").agg(usd=("usd", "sum"), shares=("TRANS_SHARES", "sum"), traded=("traded", "max"),
                                              after=("SHRS_OWND_FOLWNG_TRANS", "max")).reset_index()
        d = g.merge(s[s.DOCUMENT_TYPE == "4"], on="ACCESSION_NUMBER").merge(o.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER")
        d = d[d.RPTOWNER_RELATIONSHIP.fillna("").str.contains("officer|director", case=False)]
        d["filed"] = pd.to_datetime(d.FILING_DATE, format="%d-%b-%Y", errors="coerce")
        print(y, q, "form 4 buys by officers/directors:", len(d), flush=True)
        out.append(d)
        time.sleep(0.3)
    d = pd.concat(out)
    d["ticker"] = d.ISSUERTRADINGSYMBOL.fillna("").str.upper().str.strip().str.replace("-", ".", regex=False)
    d["paid"] = d.usd / d.shares
    d["who"], d["role"], d["name"] = d.RPTOWNERCIK, (d.RPTOWNER_RELATIONSHIP.fillna("") + "|" + d.RPTOWNER_TITLE.fillna("")).str[:60], d.ISSUERNAME.str[:40]
    d = d[(d.usd >= 5000) & d.ticker.str.fullmatch(SYM)].dropna(subset=["filed", "traded"])
    return d[["ACCESSION_NUMBER", "filed", "traded", "ticker", "name", "who", "role", "usd", "paid", "shares", "after"]].rename(columns={"ACCESSION_NUMBER": "id"})


ROW = re.compile(r"^(.*?)\s(P|S|E)(?: \(partial\))?\s+(\d\d/\d\d/\d{4})\s*(\d\d/\d\d/\d{4})\s*\$([\d,]+)")


def parse_ptr(txt):
    lines, out = txt.replace("\x00", "").splitlines(), []
    for i, ln in enumerate(lines):
        m = ROW.match(ln)
        if not m or m.group(2) != "P":
            continue
        asset = m.group(1)
        for nxt in lines[i + 1:i + 4]:
            if ROW.match(nxt) or re.match(r"\s*(F\s*S|Filing S|S\s*O|D\s*:)", nxt):
                break
            asset += " " + nxt
        t = re.search(r"\(([A-Z]{1,5}(?:[.\-/][A-Z])?)\)\s*(?:\[(\w\w)\])?", asset)
        if t and t.group(2) in (None, "ST"):
            out.append((t.group(1).replace("-", ".").replace("/", "."), m.group(3), int(m.group(5).replace(",", ""))))
    return out


def parse_options(txt):
    """Option purchases with their description line."""
    lines, out = txt.replace("\x00", "").splitlines(), []
    for i, ln in enumerate(lines):
        m = ROW.match(ln)
        if not m or m.group(2) != "P":
            continue
        block = []
        for nxt in lines[i + 1:i + 9]:
            if ROW.match(nxt):
                break
            block.append(nxt.strip())
        text = m.group(1) + " " + " ".join(block)
        t = re.search(r"\(([A-Z]{1,5}(?:[.\-/][A-Z])?)\)\s*\[(\w\w)\]", text)
        if t and (t.group(2) == "OP" or re.search(r"call option|put option", text, re.I)):
            out.append((t.group(1).replace("-", ".").replace("/", "."), m.group(3), int(m.group(5).replace(",", "")), re.sub(r"\s+", " ", " ".join(block))[:260]))
    return out


def house(options=False):
    jobs = []
    for y in range(2015, TODAY.year + 1):
        z = zipfile.ZipFile(io.BytesIO(E.http_get(f"https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{y}FD.zip", headers=WEB_UA, timeout=90).content))
        for m in ET.fromstring(z.read(f"{y}FD.xml")).iter("Member"):
            g = lambda k: (m.findtext(k) or "").strip()
            if g("FilingType") == "P":
                jobs.append((y, g("DocID"), g("FilingDate"), f"{g('First')} {g('Last')} {g('StateDst')}"))
    print("house reports:", len(jobs), flush=True)

    def one(j):
        y, doc, filed, who = j
        try:
            r = E.http_get(f"https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{y}/{doc}.pdf", headers=WEB_UA, tries=3)
            txt = subprocess.run(["pdftotext", "-layout", "-", "-"], input=r.content, capture_output=True, timeout=60).stdout.decode("utf8", "replace")
        except Exception as e:
            return "failed", []
        return ("scan" if len(txt.strip()) < 100 else "text"), [
            dict(zip(("ticker", "traded", "usd", "note"), x), id=f"H{doc}", filed=filed, who=who) for x in (parse_options(txt) if options else parse_ptr(txt))]
    with ThreadPoolExecutor(5) as ex:
        res = list(ex.map(one, jobs))
    print("house pdfs:", pd.Series([r[0] for r in res]).value_counts().to_dict(), flush=True)
    return pd.DataFrame([x for r in res for x in r[1]])


def senate(path):
    rows = []
    for rep in json.load(open(path)):
        for t in rep.get("transactions") or []:
            if t.get("type") == "Purchase" and t.get("asset_type") == "Stock":
                rows.append(dict(id="S" + rep["ptr_link"].rstrip("/").rsplit("/", 1)[1], filed=rep["date_recieved"], traded=t["transaction_date"],
                                 ticker=re.sub("<.*?>", "", t["ticker"]).strip().replace("-", "."), who=rep["office"],
                                 usd=int(re.sub(r"[^\d]", "", t["amount"].split("-")[0]) or 0)))
    return pd.DataFrame(rows)


def bars(symbols, start, end, adj, asof):
    """Daily bars as {field: dates x tickers}; asof keeps symbols that were later renamed or reused straight."""
    parts, stack = [], [sorted(symbols)[i:i + 100] for i in range(0, len(symbols), 100)]
    while stack:
        part, token = stack.pop(), None
        got = []
        try:
            while True:
                p = {"symbols": ",".join(part), "timeframe": "1Day", "start": str(start), "end": str(end), "limit": 10000,
                     "adjustment": adj, "feed": "sip", "asof": str(asof)}
                if token:
                    p["page_token"] = token
                js = E.http_get(f"{E.ALPACA_DATA}/v2/stocks/bars", params=p, headers=E.alpaca_headers(), tries=6).json()
                time.sleep(0.7)     # two jobs share the 200-a-minute limit
                for s, r in (js.get("bars") or {}).items():
                    got.append(pd.DataFrame({"t": [x["t"][:10] for x in r], "s": s, "o": [x["o"] for x in r], "c": [x["c"] for x in r], "v": [x["v"] for x in r]}))
                token = js.get("next_page_token")
                if not token:
                    break
        except RuntimeError as e:
            if "invalid symbol" in str(e) and len(part) > 1:
                stack += [part[:len(part) // 2], part[len(part) // 2:]]
                continue
            if "invalid symbol" in str(e):
                continue
            raise
        parts += got
    df = pd.concat(parts)
    df["t"] = pd.to_datetime(df.t)
    df = df.drop_duplicates(["t", "s"], keep="last").set_index(["t", "s"])
    return {k: df[k].unstack().sort_index() for k in "ocv"}


def outcomes(ev, save=None):
    ev = ev.reset_index(drop=True)
    ev["q"] = ev.filed.dt.to_period("Q")
    done = []
    for q, e in ev.groupby("q"):
        a, z = q.start_time.date(), q.end_time.date()
        if a < date(2016, 1, 1):
            continue
        last = TODAY - timedelta(days=3)         # the free plan refuses very recent prices
        syms = set(e.ticker) | {"SPY", "IWM"}
        adj = bars(syms, a - timedelta(days=130), min(z + timedelta(days=385), last), "all", min(z, last))
        raw = bars(syms, a - timedelta(days=75), min(z + timedelta(days=3), last), "raw", min(z, last))
        days = adj["c"].SPY.dropna().index
        O, C = adj["o"].reindex(days), adj["c"].reindex(days)
        rc = raw["c"].reindex(raw["c"].SPY.dropna().index)
        dv = (rc * raw["v"].reindex(rc.index)).fillna(0).rolling(20, min_periods=10).median()
        rows = []
        for r in e.itertuples():
            x = {}
            if r.ticker in C and r.ticker in rc:        # a renamed symbol can be missing from either frame
                c, o = C[r.ticker].to_numpy(), O[r.ticker].to_numpy()
                i = days.searchsorted(r.filed, side="right")       # first session after the filing date
                k = rc.index.searchsorted(r.filed, side="right") - 1
                j = rc.index.searchsorted(r.traded, side="right") - 1
                if k >= 0:
                    x["px"], x["dv"] = rc[r.ticker].iloc[k], dv[r.ticker].iloc[k]
                if j >= 0:
                    x["px_trade"] = rc[r.ticker].iloc[j]
                live = np.flatnonzero(~np.isnan(c))
                if i < len(days) and len(live) and not np.isnan(o[i]):
                    x["entry_day"], x["gap"] = days[i].date(), o[i] / c[i - 1] - 1 if i else np.nan
                    if i > 60:
                        x["prior60"] = c[i - 1] / c[i - 61] - 1
                    for h in HOLDS:
                        n = i + h - 1
                        if n >= len(days):
                            continue
                        m = live[live <= n][-1]
                        x[f"r{h}"], x[f"dead{h}"] = c[m] / o[i] - 1, int(n - m > 5)
                        x[f"spy{h}"], x[f"iwm{h}"] = C.SPY.iloc[n] / O.SPY.iloc[i] - 1, C.IWM.iloc[n] / O.IWM.iloc[i] - 1
                        if i + 1 < len(days) and n + 1 < len(days) and not np.isnan(o[i + 1]):
                            m2 = live[live <= n + 1][-1]
                            x[f"late{h}"] = c[m2] / o[i + 1] - 1
            rows.append(x)
        d = pd.concat([e.drop(columns="q").reset_index(drop=True), pd.DataFrame(rows)], axis=1)
        print(q, len(e), "events, priced", d.r5.notna().sum() if "r5" in d else 0, flush=True)
        done.append(d)
        if save:                                    # keep what is finished if a later quarter fails
            pd.concat(done).round(5).to_csv(save, index=False)
    return pd.concat(done)


def main():
    what = sys.argv[1]
    if os.path.exists(f"study/{what}_events.csv.gz"):       # filings already collected: only prices are left
        ev = pd.read_csv(f"study/{what}_events.csv.gz", parse_dates=["filed", "traded"], dtype={"who": str})
    elif what == "insider":
        ev = insiders()
    else:
        h, s = house(what == "options"), senate(sys.argv[2]) if what == "politician" else pd.DataFrame()
        print("house buys", len(h), "senate buys", len(s), flush=True)
        ev = pd.concat([h, s])
        for c in ("filed", "traded"):
            ev[c] = pd.to_datetime(ev[c], format="%m/%d/%Y", errors="coerce")
        ev = ev[ev.ticker.str.fullmatch(SYM)].dropna(subset=["filed", "traded"])
    ev = ev[ev.filed >= "2016-01-01"]
    ev.to_csv(f"study/{what}_events.csv.gz", index=False)
    print(what, "events", len(ev), flush=True)
    outcomes(ev, f"study/{what}.csv.gz")


if __name__ == "__main__":
    main()
