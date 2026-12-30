"""How far back do free Alpaca news and price bars go?"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datetime import datetime, timedelta, timezone
import replay as R
for m in ["2024-03-05", "2025-03-05", "2025-09-10", "2025-12-10", "2026-01-14", "2026-02-11", "2026-03-11", "2026-04-15",
          "2026-05-13", "2026-06-10", "2026-07-15", "2026-08-12", "2026-09-16", "2026-12-15"]:
    d = datetime.fromisoformat(m + "T14:30:00+00:00")
    js = R.get("/v1beta1/news", dict(start=R.E.iso(d), end=R.E.iso(d + timedelta(hours=1)), limit=50, include_content="false"))
    n = js.get("news", [])
    aapl = R.get("/v1beta1/news", dict(start=R.E.iso(d - timedelta(days=5)), end=R.E.iso(d), limit=50, symbols="AAPL,TSLA,NVDA", include_content="false")).get("news", [])
    b = {f: {t: len(x) for t, x in R.bars(["SPY", "PLUG"], d, d + timedelta(hours=6), "5Min", f).items()} for f in ("sip", "iex")}
    R.log.info("%s news_1h=%d big3_5d=%d first=%s bars=%s", m, len(n), len(aapl), (n or aapl or [{}])[0].get("created_at"), b)
