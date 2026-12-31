# NFL Fantasy Intelligence

A research-grade NFL player prediction platform combining machine learning forecasting, probabilistic distributions, market research tools, and an interactive web interface.

## Overview

This system provides:

- **Multi-model ensemble forecasting** — EWM baseline, LightGBM, XGBoost, and CatBoost combined via NNLS-optimized weights
- **Probabilistic output** — full predicted distributions with p10/p50/p90 quantiles, Gaussian copula simulation for correlated lineups
- **Proper scoring metrics** — CRPS, Brier score, Weighted Interval Score, log-loss, Spearman ρ, and skill scores
- **Market research tools** — Kalshi and Polymarket integration for model-vs-market probability comparison (research only, no automated trading)
- **Walk-forward backtesting** — temporally correct validation across multiple historical seasons
- **Interactive web UI** — Next.js frontend + FastAPI backend exposing all model capabilities

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML / Data | Python, LightGBM, XGBoost, CatBoost, Polars, NumPy, SciPy |
| Data source | nfl\_data\_py (nflverse), optional commercial providers |
| API | FastAPI, Pydantic, Uvicorn |
| Frontend | Next.js, React, TypeScript, Tailwind CSS, TanStack Query, Plotly.js |
| Storage | Parquet (analytical), DuckDB |
| Deployment | Docker, Docker Compose |
| Research UI | Streamlit dashboard (supplementary) |

## Quickstart

**Backend (Python API):**
```bash
# Install dependencies
uv sync

# Start the API server
uv run uvicorn nfl_intelligence.api.app:app --reload --port 8000
```

**Frontend (Next.js):**
```bash
cd web
npm install
npm run dev        # http://localhost:3000
```

**Docker (full stack):**
```bash
docker compose up
# API: http://localhost:8000
# Web: http://localhost:3000
```

**Data pipeline:**
```bash
# Update historical NFL data cache
uv run python scripts/update_historical_data.py

# Run multi-stat ML pipeline (all positions)
uv run python scripts/run_multi_stat_pipeline.py

# Run comprehensive walk-forward benchmark
uv run python scripts/run_comprehensive_benchmark.py
```

## Models

| Model | Description |
|-------|-------------|
| EWM | Exponentially weighted mean (3-game half-life) |
| LightGBM | Gradient boosted trees with early stopping on validation set |
| XGBoost | Gradient boosted trees with histogram method |
| CatBoost | Ordered boosting (symmetric trees) |
| Ensemble | NNLS-weighted average of all base models |
| StatDistributionModel | LightGBM quantile regression for p10/p25/p50/p75/p90 |
| ConformalQuantileCalibrator | CQR-based prediction interval calibration |

## Features

**Prediction system:**
- 13 fitted stat models (QB, RB, WR, TE)
- Gaussian copula simulation for correlated lineup optimization
- Conformal prediction intervals with coverage guarantees
- Era-specific model configs for 1999→present data
- Season completeness validation

**Market research (no automated trading):**
- Kalshi and Polymarket API connectors (read-only)
- Fuzzy name + stat matching for contract identification
- Edge calculation with fee-adjusted breakeven pricing
- Paper trading simulator with half-Kelly sizing

**Evaluation:**
- Skill score (normalized vs expanding season-average baseline)
- CRPS (Gaussian approximation)
- Brier score for binary threshold outcomes
- Weighted Interval Score (sharpness + calibration)
- Multi-season walk-forward benchmarking

## Web Interface Pages

- Weekly projections table (filterable by position, season, week, format)
- Player explorer with career stats and rolling trend charts
- Probability distribution explorer (interactive PDF/CDF)
- Predictability Lab leaderboard (all metrics)
- Game simulator with correlated player outcomes
- Market monitor and model-vs-market comparison
- Historical data explorer with season coverage

## Security Notes

- No real-money trading is implemented or supported
- Market data is used for research comparison only
- All predictions use only point-in-time data (no look-ahead)
- API keys are loaded from environment variables only

## Configuration

```bash
# .env
KALSHI_API_KEY=
POLYMARKET_API_KEY=
```

## Tests

```bash
uv run pytest tests/unit/ -q
# 175+ unit tests covering all core modules
```

## License

MIT
