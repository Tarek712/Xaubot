# Xaubot — XAU/USD Structural Sniper Cockpit v6

An autonomous **paper-trading and signal terminal for gold (XAU/USD)**, built in Python with FastAPI. It watches live gold prices, analyses market structure, opens and manages *simulated* positions, and streams everything to a live web cockpit — plus Telegram alerts.

No broker connection, no real orders, no API keys needed for market data.

## How it works

### Live data — no API key
A multi-tier feed, polled every 2 seconds, with automatic fallback:

1. **Swissquote** public BBO quotes for XAU/USD (primary)
2. **Binance Vision** klines (history + fallback)
3. **Kraken** OHLC (fallback)

Candles are built on 1m / 5m / 15m (`BOT_TF_MIN`). Analysis starts after 55 candles.

### The brain — `AutonomousQuantitativeBrain`
Every closed candle is scored with quantitative + structural analysis:

- **Regime detection:** Hurst exponent, Shannon entropy, ATR(14), EMA fast/slow, z-score, velocity, volatility
- **Structure:** swing highs / swing lows, volume profile (POC, VAH, VAL), smart-money concepts
- **Three policies, synthesised per regime:** `GRAVITY_MEAN_REVERSION`, `MOMENTUM_CONTINUATION`, `VOLATILITY_EXPANSION`
- **Entries — "early structural sniper":** triggers from swing extremes only when confidence ≥ **72** and spread ≤ **$0.99**; stops are derived from market structure, not fixed distances

### Sessions (UTC)
| Session | Hours | Bias |
|---|---|---|
| Asian | 22:10 – 07:00 | Mean reversion |
| London | 07:00 – 13:00 | Momentum |
| London–New York overlap | 13:00 – 17:00 | Momentum (peak liquidity) |
| New York | 17:00 – 20:30 | Neutral |
| Rollover dead-zone | 20:30 – 22:10 | **No trading** |

### Risk (simulated account)
- Starting balance **$100**, fixed **0.01 lots**
- Drawdown tracking, cooldown after consecutive losses
- Kill switch: `PANIC_CLOSE` closes the open position immediately; `TOGGLE_BOT` pauses the engine
- Every trade, lesson and KPI (wins, gross win/loss, drawdown) is stored in SQLite (WAL) and restored on restart

### Cockpit + alerts
- **Live web terminal** at `/` — price, open position, KPIs, trade log and the brain's "thoughts", updated over WebSocket
- `GET /api/state` — full engine state as JSON · `POST /api/command` — `TOGGLE_BOT`, `TOGGLE_LOT_MODE`, `PANIC_CLOSE`, `RELOAD_HISTORY`, `SAVE_TELEGRAM`, `TEST_TELEGRAM`, `SEND_DAILY_REPORT_NOW` · `WS /ws` — live stream
- **Telegram (optional):** entry, secured-profit and exit alerts + a daily report, via `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`

## Quick start

Requires Python 3.11.

```bash
pip install fastapi uvicorn websockets wsproto httpx numpy
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 — the cockpit is the terminal.

On restricted hosts (e.g. bot-hosting.net) where `pip install` to the system is blocked, `setup_packages.py` installs the same six packages into `./packages` at startup — just run the app and it self-bootstraps.

## Configuration

| Variable | Default | What it does |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — | Telegram bot token for alerts (optional) |
| `TELEGRAM_CHAT_ID` | — | Telegram chat/channel for alerts (optional) |
| `BOT_TF_MIN` | `1` | Candle timeframe: `1`, `5` or `15` minutes |
| `BOT_DB_PATH` | `autonomous_memory.db` | SQLite database file |
| `SQ_PROFILE` | `standard` | Swissquote feed profile |

## Deploy

- **Render:** `render.yaml` deploys it as a free Python web service (`uvicorn app:app`). ⚠️ The build step runs `pip install -r requirements.txt`, but this repo does not ship a `requirements.txt` — it is generated at startup by `setup_packages.py`. Add a `requirements.txt` with the six packages above before deploying on Render.
- **bot-hosting.net / any container:** the app self-installs its dependencies on first run (see `setup_packages.py`).

## Status & limitations

- **Paper trading only.** The engine simulates positions on a $100 account — it places no real orders and connects to no broker or MT5.
- Performance is tracked live in the cockpit (win rate, gross win/loss, max drawdown). No historical backtest results are published for this codebase — do not treat live paper stats as proof of future results.
- Gold is volatile and spreads widen around news and rollover; the engine blocks entries in the rollover dead-zone and above a $0.99 spread for that reason.

## Disclaimer

Research / educational tool, not financial advice. Nothing here is a recommendation to trade. Never risk money you cannot afford to lose.

## License

MIT — see [LICENSE](LICENSE).
