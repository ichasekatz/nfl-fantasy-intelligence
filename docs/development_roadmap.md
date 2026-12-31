# Development Roadmap

Generated: 2026-12-30

## Completed: Phase 1 (Data Foundation) + Phase 2 (Baseline Forecasting)

### What is working
- **Ingestion**: nflverse/nfl_data_py weekly stats, rosters, schedules, injuries, snap counts, draft picks, depth charts. Per-season Parquet caching. `available_at` timestamp on every row for point-in-time correctness.
- **Standardizer**: Raw nfl_data_py DataFrames → canonical schema. Team abbreviation normalization. Half-PPR score computation.
- **Identity**: PlayerRegistry (GSIS-based cross-provider ID resolution). TeamRegistry (all 32 teams with historical aliases: OAK→LV, SD→LAC, STL→LAR, etc.).
- **Storage**: NflDatabase (DuckDB + Parquet). DDL schemas for 7 tables (player_game_stats, play_by_play, schedules, rosters, injuries, model_predictions, model_performance).
- **Leakage protection**: Point-in-time publication lag registry. Automated leakage checks.
- **Feature store**: Rolling windows (L1, L3, L5, season), EWM (recent/moderate half-lives), season-to-date averages. Chained computation preserves all features.
- **Fantasy scoring**: ScoringRules frozen dataclass with standard, half-PPR, full-PPR, 6-pt TDs, TE premium presets. FantasyCalculator with vectorized Polars computation. Validated against known stat lines.
- **Baselines**: HistoricalMean, LastGame, Rolling3Game, EWM-recent. Scikit-learn compatible.
- **Walk-forward backtesting**: WalkForwardSplit generation. Per-split and aggregate metrics.
- **Metrics**: MAE, RMSE, MBE, Spearman ρ, pairwise accuracy, top-N accuracy (5/10/12/24), prediction interval coverage, CRPS-compatible quantile pinball loss.
- **Tests**: 42 unit tests, all passing.

### Measured baseline results (WR, 2016→2023, 5 test seasons)
| Model | MAE | RMSE | Spearman ρ | Pairwise Acc |
|---|---|---|---|---|
| Historical Mean | 5.42 | 6.89 | — | 0.00 |
| Last Game | 5.78 | 8.01 | 0.364 | 0.619 |
| Rolling 3-game | 4.87 | 6.58 | 0.457 | 0.657 |
| EWM Recent | **4.56** | **6.09** | **0.508** | **0.677** |

**These are real out-of-sample numbers on 2,120 player-weeks per test season. No train-set evaluation.**

---

## Next: Phase 3 (Opportunity + Role Modeling)

### Priority items

**3a. LightGBM model (immediate)**
- File: `src/nfl_intelligence/forecasting/lgbm_model.py` (stub exists)
- Train on all 21 feature columns (rolling, EWM, season-to-date)
- Compare against EWM baseline — MAE target <4.0 for WR
- Add quantile models (p10, p90) for prediction intervals
- Validate calibration

**3b. Multi-position pipeline**
- Run baselines and LightGBM on QB, RB, TE separately
- Build position-specific feature sets (pass_epa for QB, recv_air_yards for WR/TE)
- Track position-specific ranking accuracy (top-5 QB, top-12 RB, etc.)

**3c. Opportunity features**
- File: `src/nfl_intelligence/opportunity/` (stub exists)
- Snap count as a feature (from `fetch_snap_counts`)
- Target share rolling average
- Air yard share
- Routes run per snap
- Red-zone opportunity share

**3d. Minimum-usage filter**
- Many WR rows are inactive/0-snap players
- Add `min_fantasy_points` filter to evaluation (e.g., >1 pt actual or >2 predicted)
- Re-run all baselines with filtered evaluation to get more meaningful top-N accuracy

---

## Phase 4: Team, Coaching, and Defense (after Phase 3)

- Defensive strength adjustment (opponent EPA allowed, rush/pass defense rates)
- Offensive pace (plays per game, pass rate over expected)
- Coaching tendency features (from schedules + coaching change tracking)
- Schedule/rest features (days since last game, travel direction, timezone)

---

## Phase 5: Advanced Probabilistic Models

- LightGBM quantile regression for distributional predictions
- Bayesian hierarchical model (PyMC) for small-sample players
- Calibration diagnostics: reliability diagrams, CRPS
- Conformal prediction intervals

---

## Phase 6: Deep Learning (After Extensive Tree-Based Validation)

- Temporal Fusion Transformer for multi-horizon sequence forecasting
- Only implement after tree-based models show clear accuracy ceiling
- Architecture comparison requires at least 3 seasons of held-out data

---

## Phase 7-10: Planned (see README)

---

## Technical Debt + Known Limitations

1. **Top-N accuracy is misleadingly low** — evaluated over all rostered WRs including inactive, 0-snap players. Needs minimum-usage filter.
2. **Only 1 test split** when using 2020-2023 data — need 2016+ for meaningful variance estimation across splits.
3. **LightGBM stub exists but not trained** — needs `uv run python scripts/run_lgbm_pipeline.py`.
4. **No dashboard yet** — `dashboard/app.py` not created.
5. **Rolling features don't respect season boundaries** — a player's L3 mean in Week 1 of a new season uses late-season games from the prior year. This is intentional (it's genuinely relevant), but it's a modeling choice that should be documented.
6. **available_at timestamps are ingestion time** — for historical data, this is later than when the data was actually published. This is conservative (safe against leakage) but means historical backtests are more constrained than real-time forecasting will be.

---

## File Index (implemented)

```
src/nfl_intelligence/
├── config.py                     ✅ Settings with pydantic-settings
├── exceptions.py                 ✅ 8 narrow exception classes
├── logger.py                     ✅ loguru setup
├── ingestion/
│   ├── nflverse.py               ✅ 8 fetch methods, Parquet cache
│   ├── standardizer.py           ✅ weekly/schedule/roster standardization
│   ├── data_source_inventory.py  ✅ 10 sources documented
│   └── cli.py                    ✅ typer CLI
├── identity/
│   ├── player_registry.py        ✅ GSIS-based cross-provider resolution
│   └── team_registry.py          ✅ 32 teams + historical aliases
├── storage/
│   ├── database.py               ✅ DuckDB context manager
│   └── schemas.py                ✅ 7 DDL table schemas
├── validation/
│   └── leakage_checks.py         ✅ Point-in-time violation detection
├── feature_store/
│   └── temporal_features.py      ✅ Rolling/EWM/season-to-date features
├── fantasy_scoring/
│   ├── rules.py                  ✅ ScoringRules (all presets)
│   └── calculator.py             ✅ Vectorized Polars calculator
├── forecasting/
│   ├── baselines.py              ✅ 5 baseline models
│   └── lgbm_model.py             ✅ LightGBM stub (untrained)
├── evaluation/
│   ├── metrics.py                ✅ Full metric suite
│   └── backtesting.py            ✅ Walk-forward framework
└── [all other modules]           🔧 Stub __init__.py only
```
