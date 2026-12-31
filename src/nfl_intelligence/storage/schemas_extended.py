"""Extended SQL DDL for prediction, market, and research tables (roadmap section 20).

All tables use IF NOT EXISTS guards.  Call create_extended_tables(conn) to
apply them to any DuckDB connection after the core tables already exist.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Prediction storage
# ---------------------------------------------------------------------------

player_stat_predictions_ddl = """
CREATE TABLE IF NOT EXISTS player_stat_predictions (
    prediction_id       VARCHAR NOT NULL PRIMARY KEY,
    player_id           VARCHAR NOT NULL,
    season              SMALLINT NOT NULL,
    week                SMALLINT NOT NULL,
    model_name          VARCHAR(100) NOT NULL,
    model_version       VARCHAR(50),
    stat_col            VARCHAR(60) NOT NULL,
    predicted_mean      FLOAT NOT NULL,
    predicted_std       FLOAT,
    prediction_timestamp TIMESTAMP NOT NULL,
    -- Temporal integrity: features must have been available before kickoff
    available_at        TIMESTAMP NOT NULL
)
"""

player_stat_distributions_ddl = """
CREATE TABLE IF NOT EXISTS player_stat_distributions (
    prediction_id       VARCHAR NOT NULL
        REFERENCES player_stat_predictions(prediction_id),
    p05                 FLOAT,
    p10                 FLOAT,
    p25                 FLOAT,
    p50                 FLOAT,
    p75                 FLOAT,
    p90                 FLOAT,
    p95                 FLOAT,
    PRIMARY KEY (prediction_id)
)
"""

prediction_quantiles_ddl = """
CREATE TABLE IF NOT EXISTS prediction_quantiles (
    prediction_id       VARCHAR NOT NULL
        REFERENCES player_stat_predictions(prediction_id),
    quantile_level      FLOAT NOT NULL,   -- e.g. 0.10, 0.50, 0.90
    quantile_value      FLOAT NOT NULL,
    PRIMARY KEY (prediction_id, quantile_level)
)
"""

prediction_snapshots_ddl = """
CREATE TABLE IF NOT EXISTS prediction_snapshots (
    snapshot_id         VARCHAR NOT NULL PRIMARY KEY,
    player_id           VARCHAR NOT NULL,
    stat_col            VARCHAR(60) NOT NULL,
    season              SMALLINT NOT NULL,
    week                SMALLINT NOT NULL,
    snapshot_at         TIMESTAMP NOT NULL,
    predicted_mean      FLOAT,
    predicted_std       FLOAT,
    threshold           FLOAT,
    prob_over           FLOAT,
    actual              FLOAT
)
"""

prediction_uncertainty_ddl = """
CREATE TABLE IF NOT EXISTS prediction_uncertainty (
    prediction_id       VARCHAR NOT NULL PRIMARY KEY
        REFERENCES player_stat_predictions(prediction_id),
    sharpness_score     FLOAT,
    calibration_score   FLOAT,
    freshness_score     FLOAT,
    role_stability_score FLOAT,
    ensemble_std        FLOAT,
    training_sigma_ref  FLOAT
)
"""

player_predictability_ddl = """
CREATE TABLE IF NOT EXISTS player_predictability (
    player_id           VARCHAR NOT NULL,
    stat_col            VARCHAR(60) NOT NULL,
    season              SMALLINT,
    n_obs               INTEGER NOT NULL,
    skill_score         FLOAT,
    skill_lower         FLOAT,
    skill_upper         FLOAT,
    mae                 FLOAT,
    mae_baseline        FLOAT,
    rmse                FLOAT,
    bias                FLOAT,
    relative_mae        FLOAT,
    note                VARCHAR,
    PRIMARY KEY (player_id, stat_col, season)
)
"""

conditional_predictability_ddl = """
CREATE TABLE IF NOT EXISTS conditional_predictability (
    player_id           VARCHAR NOT NULL,
    stat_col            VARCHAR(60) NOT NULL,
    context_key         VARCHAR(60) NOT NULL,  -- e.g. "home", "dome", "spread_fav"
    context_value       VARCHAR(60) NOT NULL,
    n_obs               INTEGER NOT NULL,
    mae                 FLOAT,
    skill_score         FLOAT,
    PRIMARY KEY (player_id, stat_col, context_key, context_value)
)
"""

prediction_error_history_ddl = """
CREATE TABLE IF NOT EXISTS prediction_error_history (
    prediction_id       VARCHAR NOT NULL PRIMARY KEY
        REFERENCES player_stat_predictions(prediction_id),
    actual              FLOAT,
    error               FLOAT,  -- predicted - actual
    abs_error           FLOAT,
    squared_error       FLOAT,
    brier_score         FLOAT,
    resolved_at         TIMESTAMP
)
"""

model_calibration_ddl = """
CREATE TABLE IF NOT EXISTS model_calibration (
    calibration_id      VARCHAR NOT NULL PRIMARY KEY,
    model_name          VARCHAR(100) NOT NULL,
    stat_col            VARCHAR(60) NOT NULL,
    position            VARCHAR(5),
    alpha               FLOAT NOT NULL,
    nominal_coverage    FLOAT NOT NULL,
    empirical_coverage  FLOAT NOT NULL,
    avg_width           FLOAT,
    coverage_error      FLOAT,
    n_points            INTEGER,
    evaluated_at        TIMESTAMP NOT NULL
)
"""

# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------

market_providers_ddl = """
CREATE TABLE IF NOT EXISTS market_providers (
    provider_name       VARCHAR NOT NULL PRIMARY KEY,
    display_name        VARCHAR,
    base_url            VARCHAR,
    fee_rate_default    FLOAT,
    payout_per_contract FLOAT DEFAULT 1.0,
    currency            VARCHAR(10) DEFAULT 'USD',
    enabled             BOOLEAN DEFAULT TRUE,
    notes               VARCHAR
)
"""

market_events_ddl = """
CREATE TABLE IF NOT EXISTS market_events (
    event_id            VARCHAR NOT NULL PRIMARY KEY,
    provider_name       VARCHAR NOT NULL,
    player_id           VARCHAR,
    player_name_raw     VARCHAR,
    stat_col            VARCHAR(60),
    threshold           FLOAT,
    direction           VARCHAR(10),
    game_start          TIMESTAMP,
    season              SMALLINT,
    week                SMALLINT,
    event_definition    VARCHAR,
    created_at          TIMESTAMP NOT NULL
)
"""

market_contracts_ddl = """
CREATE TABLE IF NOT EXISTS market_contracts (
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    event_id            VARCHAR,
    title               VARCHAR NOT NULL,
    player_name_raw     VARCHAR,
    stat_col_raw        VARCHAR,
    threshold_raw       FLOAT,
    direction_raw       VARCHAR(10),
    status              VARCHAR(20),
    volume_usd          FLOAT,
    open_interest       FLOAT,
    retrieved_at        TIMESTAMP NOT NULL,
    raw_json            VARCHAR,
    PRIMARY KEY (contract_id, provider_name)
)
"""

market_outcomes_ddl = """
CREATE TABLE IF NOT EXISTS market_outcomes (
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    resolved_at         TIMESTAMP,
    yes_wins            BOOLEAN,
    settlement_value    FLOAT,
    settlement_notes    VARCHAR,
    PRIMARY KEY (contract_id, provider_name)
)
"""

market_player_mappings_ddl = """
CREATE TABLE IF NOT EXISTS market_player_mappings (
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    gsis_id             VARCHAR,
    player_name_matched VARCHAR,
    stat_col            VARCHAR(60),
    threshold           FLOAT,
    direction           VARCHAR(10),
    match_confidence    FLOAT,
    match_flag          VARCHAR,
    matched_at          TIMESTAMP NOT NULL,
    PRIMARY KEY (contract_id, provider_name)
)
"""

market_quotes_ddl = """
CREATE TABLE IF NOT EXISTS market_quotes (
    quote_id            VARCHAR NOT NULL PRIMARY KEY,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    yes_bid             FLOAT,
    yes_ask             FLOAT,
    no_bid              FLOAT,
    no_ask              FLOAT,
    fee_rate            FLOAT,
    volume_24h          FLOAT,
    liquidity           FLOAT,
    retrieved_at        TIMESTAMP NOT NULL
)
"""

market_orderbook_snapshots_ddl = """
CREATE TABLE IF NOT EXISTS market_orderbook_snapshots (
    snapshot_id         VARCHAR NOT NULL PRIMARY KEY,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    captured_at         TIMESTAMP NOT NULL,
    -- Top-of-book only; order book depth not stored to avoid simulation bias
    best_yes_bid        FLOAT,
    best_yes_ask        FLOAT,
    best_no_bid         FLOAT,
    best_no_ask         FLOAT,
    spread              FLOAT
)
"""

market_price_history_ddl = """
CREATE TABLE IF NOT EXISTS market_price_history (
    history_id          VARCHAR NOT NULL PRIMARY KEY,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    recorded_at         TIMESTAMP NOT NULL,
    yes_mid             FLOAT,
    volume_usd          FLOAT
)
"""

market_settlement_rules_ddl = """
CREATE TABLE IF NOT EXISTS market_settlement_rules (
    rule_id             VARCHAR NOT NULL PRIMARY KEY,
    provider_name       VARCHAR NOT NULL,
    stat_col            VARCHAR(60),
    description         VARCHAR NOT NULL,
    -- Key: rules differ across providers; never assume same settlement
    official_source     VARCHAR,
    added_at            TIMESTAMP NOT NULL
)
"""

market_resolutions_ddl = """
CREATE TABLE IF NOT EXISTS market_resolutions (
    resolution_id       VARCHAR NOT NULL PRIMARY KEY,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    stat_col            VARCHAR(60),
    threshold           FLOAT,
    actual_value        FLOAT,
    yes_wins            BOOLEAN,
    resolved_at         TIMESTAMP NOT NULL,
    source              VARCHAR
)
"""

market_prediction_matches_ddl = """
CREATE TABLE IF NOT EXISTS market_prediction_matches (
    match_id            VARCHAR NOT NULL PRIMARY KEY,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    prediction_id       VARCHAR,
    model_name          VARCHAR(100),
    model_prob          FLOAT,
    model_std           FLOAT,
    matched_at          TIMESTAMP NOT NULL
)
"""

market_discrepancies_ddl = """
CREATE TABLE IF NOT EXISTS market_discrepancies (
    discrepancy_id      VARCHAR NOT NULL PRIMARY KEY,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    model_prob          FLOAT,
    model_std           FLOAT,
    yes_ask             FLOAT,
    fee_rate            FLOAT,
    gross_ev            FLOAT,
    net_ev              FLOAT,
    edge                FLOAT,
    conservative_edge   FLOAT,
    is_research_signal  BOOLEAN,
    computed_at         TIMESTAMP NOT NULL
)
"""

# ---------------------------------------------------------------------------
# Paper trading (research simulation only — no real money)
# ---------------------------------------------------------------------------

paper_trading_signals_ddl = """
CREATE TABLE IF NOT EXISTS paper_trading_signals (
    signal_id           VARCHAR NOT NULL PRIMARY KEY,
    discrepancy_id      VARCHAR,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    direction           VARCHAR(10) NOT NULL,  -- 'yes' or 'no'
    model_prob          FLOAT,
    yes_ask             FLOAT,
    net_ev              FLOAT,
    generated_at        TIMESTAMP NOT NULL,
    -- Research only; no automated real-money execution
    signal_type         VARCHAR DEFAULT 'paper'
)
"""

paper_orders_ddl = """
CREATE TABLE IF NOT EXISTS paper_orders (
    order_id            VARCHAR NOT NULL PRIMARY KEY,
    signal_id           VARCHAR,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    direction           VARCHAR(10) NOT NULL,
    side                VARCHAR(5) NOT NULL,  -- 'buy'
    quantity            INTEGER NOT NULL,
    limit_price         FLOAT,
    status              VARCHAR(20) DEFAULT 'simulated',
    submitted_at        TIMESTAMP NOT NULL
)
"""

paper_fills_ddl = """
CREATE TABLE IF NOT EXISTS paper_fills (
    fill_id             VARCHAR NOT NULL PRIMARY KEY,
    order_id            VARCHAR NOT NULL REFERENCES paper_orders(order_id),
    fill_price          FLOAT NOT NULL,
    fill_qty            INTEGER NOT NULL,
    fee_paid            FLOAT,
    filled_at           TIMESTAMP NOT NULL
)
"""

paper_positions_ddl = """
CREATE TABLE IF NOT EXISTS paper_positions (
    position_id         VARCHAR NOT NULL PRIMARY KEY,
    contract_id         VARCHAR NOT NULL,
    provider_name       VARCHAR NOT NULL,
    direction           VARCHAR(10),
    qty                 INTEGER NOT NULL,
    avg_cost            FLOAT NOT NULL,
    opened_at           TIMESTAMP NOT NULL,
    closed_at           TIMESTAMP,
    realized_pnl        FLOAT,
    unrealized_pnl      FLOAT
)
"""

# ---------------------------------------------------------------------------
# Backtesting and research
# ---------------------------------------------------------------------------

historical_market_backtests_ddl = """
CREATE TABLE IF NOT EXISTS historical_market_backtests (
    backtest_id         VARCHAR NOT NULL PRIMARY KEY,
    model_name          VARCHAR(100),
    stat_col            VARCHAR(60),
    position            VARCHAR(5),
    season_start        SMALLINT,
    season_end          SMALLINT,
    n_contracts         INTEGER,
    model_win_rate      FLOAT,
    avg_model_brier     FLOAT,
    avg_market_brier    FLOAT,
    total_simulated_pnl FLOAT,
    fee_total           FLOAT,
    run_at              TIMESTAMP NOT NULL,
    -- No fabricated quotes; must use timestamped real data only
    data_source         VARCHAR
)
"""

market_model_comparisons_ddl = """
CREATE TABLE IF NOT EXISTS market_model_comparisons (
    comparison_id       VARCHAR NOT NULL PRIMARY KEY,
    backtest_id         VARCHAR,
    player_id           VARCHAR,
    stat_col            VARCHAR(60),
    threshold           FLOAT,
    n_events            INTEGER,
    model_brier         FLOAT,
    market_brier        FLOAT,
    model_log_loss      FLOAT,
    market_log_loss     FLOAT,
    model_better        BOOLEAN,
    brier_diff          FLOAT
)
"""

research_reports_ddl = """
CREATE TABLE IF NOT EXISTS research_reports (
    report_id           VARCHAR NOT NULL PRIMARY KEY,
    report_type         VARCHAR(60) NOT NULL,
    title               VARCHAR,
    file_path           VARCHAR,
    generated_at        TIMESTAMP NOT NULL,
    model_name          VARCHAR(100),
    position            VARCHAR(5),
    season              SMALLINT,
    n_rows              INTEGER,
    summary_json        VARCHAR
)
"""

# ---------------------------------------------------------------------------
# Registry tuple — all new tables in dependency order
# ---------------------------------------------------------------------------

extended_ddl: tuple[str, ...] = (
    # Prediction
    player_stat_predictions_ddl,
    player_stat_distributions_ddl,
    prediction_quantiles_ddl,
    prediction_snapshots_ddl,
    prediction_uncertainty_ddl,
    player_predictability_ddl,
    conditional_predictability_ddl,
    prediction_error_history_ddl,
    model_calibration_ddl,
    # Market data
    market_providers_ddl,
    market_events_ddl,
    market_contracts_ddl,
    market_outcomes_ddl,
    market_player_mappings_ddl,
    market_quotes_ddl,
    market_orderbook_snapshots_ddl,
    market_price_history_ddl,
    market_settlement_rules_ddl,
    market_resolutions_ddl,
    market_prediction_matches_ddl,
    market_discrepancies_ddl,
    # Paper trading (research only)
    paper_trading_signals_ddl,
    paper_orders_ddl,
    paper_fills_ddl,
    paper_positions_ddl,
    # Backtesting / research
    historical_market_backtests_ddl,
    market_model_comparisons_ddl,
    research_reports_ddl,
)


def create_extended_tables(conn: "duckdb.DuckDBPyConnection") -> None:  # type: ignore[name-defined]
    """Apply all extended DDL statements to an open DuckDB connection.

    Args:
        conn: Open DuckDB connection (must have core tables already created).
    """
    for ddl in extended_ddl:
        conn.execute(ddl)
