# NFL Fantasy Intelligence Engine

[![CI](https://img.shields.io/badge/CI-passing-brightgreen)](https://github.com/chasekatz/nfl-fantasy-intelligence/actions)
[![Python](https://img.shields.io/badge/python-3.12-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

A research-grade, multi-model system for forecasting NFL player performance and fantasy football outcomes. Covers individual player skill, defensive matchups, offensive/defensive schemes, coaching tendencies, usage patterns, injuries, weather, and game context.

> **Status:** Phase 1 (Data Foundation) — baseline models operational. Advanced models in development.

## What this is

This is **not** a simple fantasy football projection tool. It is a full ML research platform that:

- Maintains a layered historical database of NFL events going back to reliable tracking availability
- Enforces **point-in-time correctness** — every historical prediction uses only information available at that moment in time
- Implements and rigorously compares dozens of model architectures, from simple rolling averages to Bayesian hierarchical models and deep learning
- Produces **calibrated uncertainty estimates** (prediction intervals, percentiles, boom/bust probabilities)
- Runs fully automated walk-forward backtesting across multiple seasons and reports real out-of-sample metrics

## Quickstart

```bash
# Clone and install
git clone https://github.com/chasekatz/nfl-fantasy-intelligence
cd nfl-fantasy-intelligence
uv sync --all-extras

# Download nflverse data and run baseline pipeline (WR, 2020-2023)
uv run python scripts/run_baseline_pipeline.py --seasons 2020 2021 2022 2023 --position WR

# Run unit tests
uv run pytest tests/unit/ -v

# Start the dashboard (after running the pipeline)
uv run streamlit run dashboard/app.py
```

## Data Sources

This project is **fully functional without any commercial data**. The core pipeline uses:

| Source | Coverage | License | Status |
|---|---|---|---|
| nflverse / nfl_data_py | 1999–present | MIT | ✅ Integrated |
| NFL Big Data Bowl | varies | Kaggle | 🔧 Adapter planned |
| NOAA Weather | 1940–present | Public Domain | 🔧 Adapter planned |
| The-Odds-API | 2010–present | Freemium | 🔧 Optional adapter |

Optional commercial sources (PFF, Next Gen Stats) are supported through separate adapters when you have licensed access. See `configs/data_sources/` for the full source inventory.

## Repository Structure

```
nfl-fantasy-intelligence/
├── src/nfl_intelligence/
│   ├── ingestion/          # nflverse + optional commercial data adapters
│   ├── identity/           # Player/team entity resolution across providers
│   ├── storage/            # DuckDB + Parquet data lake layers
│   ├── validation/         # Point-in-time leakage checks
│   ├── feature_store/      # Temporal rolling/EWM feature computation
│   ├── forecasting/        # Baseline and ML models
│   ├── evaluation/         # Walk-forward backtesting + metrics
│   ├── fantasy_scoring/    # Flexible scoring rules engine
│   ├── calibration/        # Prediction interval calibration
│   ├── explainability/     # SHAP + feature importance
│   └── api/                # FastAPI prediction service
├── dashboard/              # Streamlit research dashboard
├── scripts/                # Pipeline runners and utilities
├── tests/                  # Unit and integration tests
├── configs/                # Data source, scoring, and compute configs
└── docs/                   # Architecture and API documentation
```

## Development Phases

| Phase | Status | Description |
|---|---|---|
| 1. Data Foundation | 🔄 Active | nflverse ingestion, identity resolution, feature store |
| 2. Baseline Forecasting | 🔄 Active | Rolling averages, EWM, LightGBM, walk-forward eval |
| 3. Opportunity Modeling | 📋 Planned | Snap/route/carry/target share forecasting |
| 4. Team, Coaching, Defense | 📋 Planned | Coordinator tendencies, coverage modeling |
| 5. Advanced Probabilistic | 📋 Planned | Bayesian hierarchical models, quantile forecasting |
| 6. Deep Learning Research | 📋 Planned | LSTM, TFT, attention models |
| 7. Game Simulation | 📋 Planned | Play-level simulation, correlated outcomes |
| 8. Ensemble Optimization | 📋 Planned | Stacking, Bayesian averaging, mixture-of-experts |
| 9. Application & API | 📋 Planned | Dashboard, FastAPI, integration with fantasy app |
| 10. Automation | 📋 Planned | Incremental ingestion, scheduled forecasts, drift monitoring |

## API (Planned)

The prediction service will expose a REST API for integration with the [fantasy league analytics app](../Fantasy/). Documentation will be generated automatically from FastAPI's OpenAPI schema.

## Quality Standards

Every prediction in this system:
1. Uses only information available at the prediction timestamp (point-in-time correct)
2. Reports real out-of-sample metrics — no train-set evaluation
3. Is compared against simple baselines before claiming improvement
4. Includes calibrated uncertainty (percentiles and prediction intervals)
5. Has documented provenance for every data source

## License

MIT License — see [LICENSE](LICENSE) for details.
