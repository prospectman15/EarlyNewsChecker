# Insider / politician buy test: rules fixed before any results were seen (2026-12-22)

Data: every SEC Form 4 open-market purchase (code P) by an officer or director since 2016;
House purchase reports since 2016; Senate purchase reports to March 2021 (public dataset).
Prices: Alpaca consolidated daily bars, split and dividend adjusted, delisted names included.

Entry: the open of the first trading day AFTER the filing date. Never the trade date.
Exit: close after 1, 5, 20, 60, 120, 250 trading days. If the stock stops trading, last price.
Filters: price >= $2, 20-day median dollar volume >= $500k; insider price within 25% of the
market close on the trade date (drops private placements and wrong tickers).
One event per stock per 30 days per rule.
Slippage each way by daily dollar volume: >=50M 0.05%, 10-50M 0.15%, 2-10M 0.40%, 0.5-2M 1.0%.
Compared with SPY (S&P 500) and IWM (small caps) over the same days.

Insider rules: any >=10k | CEO/CFO >=100k | 2+ insiders in 14 days | 3+ insiders, 250k in 30 days |
single >=1M | quiet (dollar volume <10M) and >=100k | quiet and 3+ insiders | >=100k after a 20%+ fall.
Politician rules: any | >=50k | 2+ members in 30 days | quiet (<50M) and >=15k | filed within 10 days of trade.

Pass = net return above SPY in BOTH 2016-2021 and 2022-2026, month-clustered t >= 2 in each,
above IWM in both, and still positive with the best 1% of trades removed.
With this many rules and holds, a few will look good by luck, so one half alone never counts.
