# Swing LEAPS Dashboard

Static dashboard that flags swing **lows** (buy a 2-year+ ATM call) and swing **highs** (sell) for ~100 stocks in four portfolios (TipRanks Buy, AI stock ranker, Commercial biotech, Market indices), back-tests the detector with **anchored walk-forward validation**, and rates each stock's swing-trading suitability.

Live: https://tridentw3.github.io/swing-leaps-dashboard/

**Not investment advice.** Educational back-test; options can lose their entire premium.

## How it works
- `swing_engine.py` — indicators, ZigZag ground truth, per-stock tuning, walk-forward scoring, Black-Scholes LEAPS economics, suitability score.
- `run_all.py` — reads the universe from `tridentw3/oversold-dashboard`, downloads prices (yfinance), writes `data/summary.json` and `data/s/<TICKER>.json`.
- `index.html` — vanilla JS + Plotly front end (Today board, Stock detail, Suitability board, Methodology).
- `.github/workflows/nightly.yml` — runs the scan on weekdays after the US close and commits the refreshed data; GitHub Pages serves the `main` branch.

Run locally: `pip install -r requirements.txt && python run_all.py && python -m http.server`

See the in-app **Methodology** page for definitions and caveats.
