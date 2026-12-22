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

# Addendum: follow only proven winners (Chase's idea, 2026-12-22; fixed before results)

No hindsight: on each filing date a person is judged only on their earlier buys whose 120-trading-day
result was already finished by then, measured as a copier would have earned it (open after filing,
slippage included, against SPY). Politicians need 10+ finished buys, insiders 3+.
- Winner: average result above SPY by 2%+ and more than half of the buys ahead of SPY.
- Top 10 (politicians): the ten best averages among eligible members that day, if positive.
Holds 60, 120, 250 days; same pass test as above. The mirror group (losers so far) is shown too:
if past record matters, winners must beat losers.
Pelosi alone is a hindsight pick, shown for information only. Option purchases are listed separately
and treated as buying the underlying stock, because no option price history before 2024 is available.

Diversity check (Chase, 2026-12-22, added after seeing the politician winners table but before this result):
"Diversified winners" also need 10+ different stocks (insiders: not applicable, they buy their own company)
and an average that stays 2%+ above SPY after removing their two best stocks, again using only finished results.
