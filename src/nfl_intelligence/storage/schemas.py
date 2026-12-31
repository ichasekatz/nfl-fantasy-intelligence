"""SQL DDL strings for the NFL intelligence core database tables.

All tables use IF NOT EXISTS guards so they are safe to run on an existing
database. The model_predictions and model_performance tables form the
prediction archive; every other table stores source or derived data.
"""

from __future__ import annotations

player_game_stats_ddl = """
CREATE TABLE IF NOT EXISTS player_game_stats (
    -- Identity
    player_id       VARCHAR NOT NULL,
    game_id         VARCHAR NOT NULL,
    season          SMALLINT NOT NULL,
    week            SMALLINT NOT NULL,
    position        VARCHAR(5),
    team            VARCHAR(5),
    opponent        VARCHAR(5),

    -- Passing
    completions     SMALLINT,
    attempts        SMALLINT,
    passing_yards   SMALLINT,
    passing_tds     SMALLINT,
    interceptions   SMALLINT,
    sacks           SMALLINT,
    sack_yards      SMALLINT,
    passing_air_yards    SMALLINT,
    passing_yards_after_catch SMALLINT,
    pacr            FLOAT,
    dakota          FLOAT,
    passing_epa     FLOAT,
    cpoe            FLOAT,
    air_yards_per_attempt FLOAT,

    -- Rushing
    carries         SMALLINT,
    rushing_yards   SMALLINT,
    rushing_tds     SMALLINT,
    rushing_fumbles SMALLINT,
    rushing_fumbles_lost SMALLINT,
    rushing_first_downs SMALLINT,
    rushing_epa     FLOAT,

    -- Receiving
    receptions      SMALLINT,
    targets         SMALLINT,
    receiving_yards SMALLINT,
    receiving_tds   SMALLINT,
    receiving_fumbles SMALLINT,
    receiving_fumbles_lost SMALLINT,
    receiving_air_yards SMALLINT,
    receiving_yards_after_catch SMALLINT,
    receiving_first_downs SMALLINT,
    receiving_epa   FLOAT,
    target_share    FLOAT,
    air_yards_share FLOAT,
    wopr            FLOAT,
    racr            FLOAT,

    -- Special Teams
    special_teams_tds SMALLINT,

    -- Fantasy scoring (computed)
    fantasy_points_std  FLOAT,
    fantasy_points_hppr FLOAT,
    fantasy_points_ppr  FLOAT,

    -- Snap counts (when available)
    offense_snaps   SMALLINT,
    offense_pct     FLOAT,

    PRIMARY KEY (player_id, game_id)
)
"""

play_by_play_ddl = """
CREATE TABLE IF NOT EXISTS play_by_play (
    -- Identity
    play_id         VARCHAR NOT NULL,
    game_id         VARCHAR NOT NULL,
    season          SMALLINT NOT NULL,
    week            SMALLINT NOT NULL,

    -- Teams
    posteam         VARCHAR(5),
    defteam         VARCHAR(5),
    home_team       VARCHAR(5),
    away_team       VARCHAR(5),

    -- Situation
    play_type       VARCHAR(20),
    down            SMALLINT,
    ydstogo         SMALLINT,
    yardline_100    SMALLINT,
    game_seconds_remaining INTEGER,
    half_seconds_remaining INTEGER,
    score_differential SMALLINT,
    ep              FLOAT,
    epa             FLOAT,
    wp              FLOAT,
    wpa             FLOAT,
    success         BOOLEAN,

    -- Player involvement
    passer_id       VARCHAR,
    rusher_id       VARCHAR,
    receiver_id     VARCHAR,
    passer_player_name    VARCHAR,
    rusher_player_name    VARCHAR,
    receiver_player_name  VARCHAR,

    -- Pass metrics
    pass_length     VARCHAR(10),
    pass_location   VARCHAR(10),
    air_yards       SMALLINT,
    yards_after_catch SMALLINT,
    yards_gained    SMALLINT,
    complete_pass   BOOLEAN,
    incomplete_pass BOOLEAN,
    interception    BOOLEAN,

    -- Rush metrics
    run_location    VARCHAR(10),
    run_gap         VARCHAR(10),

    -- Outcomes
    td_team         VARCHAR(5),
    touchdown       BOOLEAN,
    pass_touchdown  BOOLEAN,
    rush_touchdown  BOOLEAN,
    return_touchdown BOOLEAN,
    sack            BOOLEAN,
    fumble          BOOLEAN,
    fumble_lost     BOOLEAN,
    penalty         BOOLEAN,

    -- Scheme context (nflverse extended)
    shotgun         BOOLEAN,
    no_huddle       BOOLEAN,
    qb_dropback     BOOLEAN,
    qb_scramble     BOOLEAN,
    pass_oe         FLOAT,

    PRIMARY KEY (play_id)
)
"""

schedules_ddl = """
CREATE TABLE IF NOT EXISTS schedules (
    game_id         VARCHAR NOT NULL PRIMARY KEY,
    season          SMALLINT NOT NULL,
    week            SMALLINT NOT NULL,
    game_type       VARCHAR(10),
    home_team       VARCHAR(5) NOT NULL,
    away_team       VARCHAR(5) NOT NULL,
    game_date       DATE,
    gametime        VARCHAR(10),
    stadium         VARCHAR(100),
    surface         VARCHAR(30),
    roof            VARCHAR(20),

    -- Weather at kickoff
    temp            FLOAT,
    wind            FLOAT,
    humidity        FLOAT,

    -- Results
    home_score      SMALLINT,
    away_score      SMALLINT,
    total_score     SMALLINT,
    spread_line     FLOAT,
    total_line      FLOAT,

    -- Computed
    home_win        BOOLEAN,
    overtime        BOOLEAN
)
"""

rosters_ddl = """
CREATE TABLE IF NOT EXISTS rosters (
    player_id           VARCHAR NOT NULL,
    season              SMALLINT NOT NULL,
    week                SMALLINT NOT NULL,
    team                VARCHAR(5),
    position            VARCHAR(5),
    depth_chart_position VARCHAR(10),
    status              VARCHAR(20),
    snap_pct            FLOAT,
    full_name           VARCHAR(100),
    PRIMARY KEY (player_id, season, week)
)
"""

injuries_ddl = """
CREATE TABLE IF NOT EXISTS injuries (
    player_id           VARCHAR NOT NULL,
    season              SMALLINT NOT NULL,
    week                SMALLINT NOT NULL,
    report_date         DATE,
    primary_injury      VARCHAR(100),
    practice_status     VARCHAR(50),
    game_status         VARCHAR(50),
    was_active          BOOLEAN,
    PRIMARY KEY (player_id, season, week)
)
"""

model_predictions_ddl = """
CREATE TABLE IF NOT EXISTS model_predictions (
    prediction_id           VARCHAR NOT NULL PRIMARY KEY,
    player_id               VARCHAR NOT NULL,
    game_id                 VARCHAR NOT NULL,
    model_name              VARCHAR(100) NOT NULL,
    model_version           VARCHAR(50) NOT NULL,

    -- Temporal integrity: when this prediction was made and when
    -- the input features were available (must be before kickoff)
    prediction_timestamp    TIMESTAMP NOT NULL,
    available_at_timestamp  TIMESTAMP NOT NULL,

    scoring_format          VARCHAR(20) NOT NULL,

    -- Point estimates
    projected_fantasy_points FLOAT NOT NULL,
    projected_std           FLOAT,

    -- Distribution percentiles
    p05                     FLOAT,
    p10                     FLOAT,
    p25                     FLOAT,
    p50                     FLOAT,
    p75                     FLOAT,
    p90                     FLOAT,
    p95                     FLOAT,

    -- Probabilities
    prob_inactive           FLOAT,
    prob_bust               FLOAT,
    prob_boom               FLOAT
)
"""

model_performance_ddl = """
CREATE TABLE IF NOT EXISTS model_performance (
    prediction_id           VARCHAR NOT NULL PRIMARY KEY
        REFERENCES model_predictions(prediction_id),
    actual_fantasy_points   FLOAT NOT NULL,
    error                   FLOAT,
    abs_error               FLOAT,
    squared_error           FLOAT,

    -- Rank-based accuracy (populated after full week resolves)
    rank_at_position        SMALLINT,
    actual_rank_at_position SMALLINT,
    rank_error              SMALLINT
)
"""

# Convenience tuple for initializing a fresh database in one call.
all_ddl: tuple[str, ...] = (
    player_game_stats_ddl,
    play_by_play_ddl,
    schedules_ddl,
    rosters_ddl,
    injuries_ddl,
    model_predictions_ddl,
    model_performance_ddl,
)
