# Results (2026-12-30). Rules in PLAN.md; full output in results_setups.txt and results_direction.txt

**Nothing tested beat the current rules, and the current rules lose money after costs.**

## Today's rules, replayed 2026-05-13 to 2026-12-29 (156 days, news setups, $5+)
| | trades | win | avg R | 95% range |
|---|---|---|---|---|
| Old backtest fills (IEX setups) | 2,157 | 32% | +0.10 | 0.00 to +0.23 |
| Realistic fills (IEX, as live) | 1,762 | 29% | -0.12 | -0.22 to 0.00 |
| Realistic, first 5 a day | 748 | 27% | -0.14 | -0.30 to +0.03 |
| Realistic fills (SIP setups) | 3,267 | 28% | -0.20 | -0.27 to -0.14 |

First 5 a day at $5,000 each: about -$6,300 in total. IEX and SIP agree on few setups: 832 shared
of 2,157 IEX and 3,777 SIP.

## Final test 2026-10-12 to 2026-11-20 (IEX), average R after costs
Today's rules +0.01, waiting stop order +0.05, limit at planned price -0.07, double stop 0.00, with the
market +0.14, take-or-skip model -0.15. Every difference from today's rules is within noise.

## Direction (final test, 22,065 stock-days, move to the close vs SPY)
Words 50.1% right, reaction 49.8%, both 49.8%, keyword sentiment 50.6%. Most confident calls all lost
after costs, except following the first move (+0.04%, range -0.34 to +0.37, negative without its best
3 days). Betting against the move looked good on validation (+0.13%) and failed the final test (-0.44%).
Upgrades: +1.3% by the first tradable price, then -0.09% to the close.

## Limits
Seven months only; headlines plus summaries, not full articles; prices from 2+ minutes after the
news; chatter setups not covered; costs assumed 0.1% per fill; borrow list is today's.
