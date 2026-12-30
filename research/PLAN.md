# Can past setups teach the scanner what to buy? (rules written 2026-12-29 ET, before any result)

**Data.** Every Alpaca headline about 1-2 stocks, 2025-01-02 to 2026-12-29, not limited to
stocks still listed today. The live entry rules (`timing.py`, unchanged) are replayed on each.
Stocks under $5 at entry (actual price that day) are dropped. News setups only: chatter
history does not exist before December 2026.

**Two price feeds.** The live scanner reads IEX bars (a small slice of all volume); the old
backtest used SIP (all volume). Setups are found with each. IEX-found setups are the main
group because that is what runs live. Results are always priced on SIP 1-minute bars.

**Costs.** 0.1% per fill (0.05% and 0.2% shown too). Stops that gap fill at the open price.

**Fill versions**
- OLD: the old backtest. Filled exactly at the trigger, stop ignored during the entry bar.
- A (today's rules, the baseline): market order 2 minutes after the entry bar closes; skipped if
  past the stop or more than 1R away; stop checked every minute; 60-minute time stop under
  +0.5R; out 5 minutes before the close.
- B: a stop order already waiting at the trigger price, live from 2 minutes into the entry bar.
- C: a limit order at the planned price for 15 minutes after detection.

**Simple changes to A, one at a time**
- D: stop twice as far away. (Compared in % per trade as well, since R changes meaning.)
- E: only trade in the direction SPY has moved since the open.

**Take-or-skip model on A.** Ridge and shallow gradient boosting predict net R (clipped to
-1.5..5) from facts known at entry. Model type and share kept (top 50% or 30%) are chosen on the
validation period, then refit on train + validation and scored once on the test period.

**Split by date**
- Train 2025-01-02 to 2025-12-31; validation 2026-01-01 to 2026-06-30
- Final test 2026-07-01 to 2026-11-20, looked at once
- 2026-11-23 onward was used in earlier tests, so it is shown separately and decides nothing

**A change "works" only if, on the final test,** its average beats A with a 95% interval for the
difference (resampling whole days) above zero, its own average is above zero after costs, and it
is still above zero without its best 3 days. Otherwise the answer is "nothing beats the current
rules". Also shown: first 5 a day (the live cap), longs and shorts, and shorts limited to stocks
Alpaca lists today as easy to borrow (today's list, so only approximate for the past).

# Part 2: does the news say up or down? (added at Chase's request, still before any result)

**Every** news stock-day over $5 is used, not only entry setups. The clock starts at a price you
could really have traded: the first 5-minute bar opening 2+ minutes after the news (9:35 for
overnight news). News tagged to the wrong company is dropped when the text names neither the
company nor the ticker; stocks we have no name for are checked separately.

**Target:** the stock's move from that price to 5 minutes before the close, minus SPY's (main).
60 minutes and next-day close are secondary.

**Guessers compared**
- keyword sentiment (what the scanner has now); "keep going" (follow the first reaction)
- words: logistic regression on the actual words and word pairs of headline + summary
- reaction: shallow gradient boosting on first price and volume reaction plus stock context
- both: the same boosting with the words score added (made out-of-fold, by date)

Same dates for train, validation and final test. Settings are chosen on validation only.
Reported: % right overall and on the 10% most confident calls (cut-off set on validation), and
average return on those calls after 0.2% round-trip cost.
**Works only if,** on the final test, the confident calls earn more than zero after costs with a
95% whole-day interval above zero, and still do without their best 3 days.
Results by news type (earnings, offering, FDA and so on) are descriptive only.

# Change made after a data check, still before any result
Alpaca returns prices for 2024 onward but no headlines before about 2026-05-12, so two years of
news is not possible from this source. New dates for both parts:
- Train 2026-05-13 to 2026-08-31; validation 2026-09-01 to 2026-10-09
- Final test 2026-10-12 to 2026-11-20, looked at once
- 2026-11-23 onward shown separately (seen in earlier tests)

# Added after seeing train + validation only, before opening the final test
On validation, stocks that jumped or fell most on the news tended to reverse. One extra guesser for
the final test: **"fade"**, bet against the first reaction, using the same 10% cut-off as "keep going".
It counts only under the same rule as the others. Model settings are locked: IEX ridge 50%, SIP ridge 30%.
