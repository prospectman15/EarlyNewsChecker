# Creator picks test: rules fixed before any results were seen (2026-12-22)

Question (Chase): buy a stock a creator pitches, if research says the pitch makes sense and the
stock has not already gone up. Does that beat the S&P 500?

Picks, all with the original posting time:
- YouTube: VideoConviction (Georgia Tech, CC BY-NC 4.0, github.com/gtfintechlab/VideoConviction), 288 videos from
  22 stock channels, 2018-2024, labelled by hand. Every "Buy" is used, including losers and penny stocks.
- Reddit: written stock pitches from the Arctic Shift archive, 2019 on, by the flairs listed in collect.py.
  Archived posts include ones deleted later. Bearish posts are dropped by fixed words, never by result.
Instagram is not covered: no dated archive of past posts exists that can be read. These are stand-ins.

Entry: open of the first session after the post. Exit: close after 5, 20, 60, 120, 250 trading days; last
price if the stock stopped trading. Price >= $2 and 20-day median dollar volume >= $500k. One pick per
stock per 30 days per rule. Slippage each way by daily dollar volume: >=50M 0.05%, 10-50M 0.15%, 2-10M 0.40%, less 1.0%.
Compared with SPY (S&P 500) over the same days; QQQ and IWM shown too.

Groups:
1 all picks | 2 argued | 3 not run up | 4 already ran up (mirror) | 5 solid company | 6 CHASE = 2+3+5 |
7 creator with a good record so far
- argued: YouTube conviction 2 or 3 of 3; Reddit text of 1,500+ characters.
- not run up: at most +5% over the last 5 and +10% over the last 20 sessions before entry, and opening gap at most +3%.
- solid company, from SEC filings already public that day: sales $50M+ a year, latest quarter's sales up 10%+,
  and a profit or positive operating cash flow over 12 months. Missing data fails.
- good record: 3+ earlier picks whose 60-day result was already finished, averaging above SPY.

Main test: group 6 held 60 sessions. PASS = after costs above SPY in Reddit 2019-2022, in Reddit 2023-2026 and in YouTube,
month-clustered t >= 2 on everything pooled, and still positive without the best 1% (at least one pick) of trades.
Everything else is context: 7 groups x 5 holds will throw up lucky cells.

Known before writing this: the dataset's authors report that these YouTube buys trailed the S&P 500 overall
and that high conviction did better than low.
Limits: "solid company" is a mechanical stand-in for Chase's own research. Company data is missing more
often for companies that later vanished, which flatters groups 5 and 6.

# Result (2026-12-22): FAILED on YouTube; Reddit not tested
Both Reddit archives were down (Arctic Shift HTTP 500, PullPush timeouts), so the Reddit half never ran.
YouTube, group 6 held 60 sessions: 51 picks, 3.5% behind the S&P 500 on average, 37% beat it. No group and hold passed.
Checked afterwards, not in the plan: "solid company" held 250 sessions averaged 11.5% ahead, but 1.3% ahead without
its two best stocks and the median pick trailed. Picks that had already run up trailed calm ones at 60, 120 and
250 sessions when each result is capped at +/-100%.
