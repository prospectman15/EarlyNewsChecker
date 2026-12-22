# EarlyNewsChecker

> **Disclaimer:** This project is for education and research only. It is **not financial advice**
> and not a recommendation to buy or sell any security. Its alerts can be wrong, backtests don't
> guarantee future results, and trading can lose money. If you use this code or its alerts, you do
> so at your own risk. The code is provided "as is", without warranty (see [LICENSE](LICENSE)).

Tells you **what to trade and when**, and paper-trades every call on Alpaca (fake money)
so the track record is measured on real fills.

1. **News and chatter in.** Alpaca/Benzinga company news (free), SEC 8-K filings,
   PR Newswire and Business Wire, Stocktwits, plus Bluesky and Wikipedia for breaking
   events. Reddit only if `REDDIT_CLIENT_ID`/`REDDIT_CLIENT_SECRET` are set.
2. **Watch.** News about 1-2 stocks starts a 60-minute price watch: right away during
   market hours, or from the next open for overnight / pre-market news.
3. **Price confirms and picks the side.** Volume at least 2x normal, a 1.5%+ push,
   a pullback to the 9-EMA, then a breakout (long) or breakdown (short). Timing logic
   adapted from [AskElira/newswave](https://github.com/AskElira/newswave) (MIT license).
4. **ENTRY alert in Discord** with entry, stop, exit plan and the measured track record.
   At most 5 a day (first come). Plan: out after 60 min unless at least +0.5R,
   otherwise out by the close. Never held overnight.
5. **Paper trade.** Each ENTRY places an Alpaca *paper* order (endpoint fixed to
   paper-api) risking about $100, with a stop order. Results go to
   `dataset/paper_trades.csv` and a PAPER EXIT message.
6. **Learn.** Daily: price outcomes for every signal, retrain, and replay the entry rule
   on the untouched test period (`model/metrics.json`).

Research and paper trading only. Not financial advice.

## Long-term picks (`longterm.py`)
Separate from the day-trading scanner.

- **Sundays:** scores every liquid NYSE/Nasdaq company on 12 checks (sales growth, profit,
  free cash flow, dilution, debt, trend, valuation) using free SEC filings and Alpaca prices,
  then posts buy, trim and sell ideas with reasons. Banks, insurers, REITs and foreign
  companies that don't file quarterly with the SEC are left out.
- **Tue-Sat mornings:** updates the portfolio and reads every new SEC Form 4. Alerts when
  3+ officers or directors bought their own stock on the open market within 30 days.
- **Tracking:** a simulated $10,000 portfolio of up to 12 stocks against the S&P 500, in
  `dataset/longterm/`. With `ALPACA_LT_API_KEY` and `ALPACA_LT_SECRET_KEY` set, the same
  portfolio is also bought in its own Alpaca paper account, never the scanner's.

## Files
| File | What it does |
| --- | --- |
| `engine.py` | Shared logic: sources' tickers, sentiment, catalysts, clustering, NYSE calendar, Alpaca/yfinance prices, outcomes |
| `timing.py` | Entry timing (volume, push, pullback, breakout) and exit simulation |
| `scanner.py` | Live loop, Discord alerts, Alpaca paper orders (`--loop`, `--once`, `--dry-run`, `--test-alert`) |
| `backfill.py` | History: Alpaca news (`--source news`), Stocktwits, Reddit archives; outcomes |
| `train.py` | Chronological train/validation/test, alert threshold, entry replay |
| `longterm.py` | Long-term growth picks, insider buying, tracking (`weekly`, `daily`, `backtest`) |
| `.github/workflows/longterm.yml` | Sunday picks, Tue-Sat portfolio and insider update |
| `.github/workflows/scan.yml` | Weekdays from 6:30 ET through the close |
| `.github/workflows/learn.yml` | Daily outcomes + retrain; manual backfill |

## Settings (environment variables)
`MAX_ENTRIES_PER_DAY` (5), `PAPER_TRADING` (1 = on), `PAPER_RISK_USD` (100),
`PAPER_MAX_POSITION_PCT` (10), `SEND_WATCH` (0 = no WATCH messages), `WATCH_MINUTES` (60).

Secrets: `DISCORD_WEBHOOK_URL`, `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (paper account).

## License
MIT, see [LICENSE](LICENSE). Entry timing adapted from [AskElira/newswave](https://github.com/AskElira/newswave) (MIT); its copyright notice is kept in LICENSE.
