"""Basic integration tests for the FastAPI application."""

import pytest
from fastapi.testclient import TestClient

from nfl_intelligence.api.app import app

client = TestClient(app, raise_server_exceptions=False)


class TestHealthEndpoints:
    def test_health_ok(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"

    def test_metrics_responds(self):
        resp = client.get("/metrics")
        # 200 when pipeline results exist, 404 otherwise (expected in test env)
        assert resp.status_code in {200, 404}


class TestSeasonInfo:
    def test_current_season_returns_json(self):
        resp = client.get("/season/current")
        assert resp.status_code == 200
        body = resp.json()
        assert "season" in body
        assert isinstance(body["season"], int)
        assert body["season"] >= 2020


class TestDataQualityRoutes:
    def test_coverage_matrix_returns_list(self):
        resp = client.get("/data-quality/coverage-matrix?start_season=2016&end_season=2020")
        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body, list)
        assert len(body) > 0

    def test_coverage_matrix_row_shape(self):
        resp = client.get("/data-quality/coverage-matrix?start_season=2022&end_season=2022")
        body = resp.json()
        for row in body:
            assert "season" in row
            assert "source" in row
            assert "available" in row


class TestProjectionsRoutes:
    def test_projections_all_params_optional(self):
        # All params have defaults, so route should respond (200 if data, 404 if not)
        resp = client.get("/projections")
        assert resp.status_code in {200, 404}

    def test_projections_with_valid_params(self):
        resp = client.get("/projections?season=2023&week=1&position=QB")
        assert resp.status_code in {200, 404}

    def test_projections_invalid_week(self):
        resp = client.get("/projections?week=99")
        assert resp.status_code == 422


class TestPredictabilityRoutes:
    def test_predictability_endpoint(self):
        resp = client.get("/predictability")
        assert resp.status_code in {200, 404, 422}


class TestMarketsRoutes:
    def test_markets_contracts_returns_list(self):
        resp = client.get("/markets/contracts")
        assert resp.status_code in {200, 422, 500}
        if resp.status_code == 200:
            assert isinstance(resp.json(), list)


class TestPaperTradingRoutes:
    def test_paper_signals_endpoint(self):
        resp = client.get("/paper-trading/signals")
        assert resp.status_code in {200, 404, 422}


class TestDistributionsRoutes:
    def test_families_responds(self):
        resp = client.get("/distributions/families")
        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body, (list, dict))
        assert len(body) > 0

    def test_player_distribution_missing_params(self):
        resp = client.get("/distributions/player")
        assert resp.status_code == 422  # player_id required


class TestCalibrationRoutes:
    def test_conformal_needs_data(self):
        resp = client.get("/calibration/conformal?position=QB&stat_col=passing_yards&season=2023")
        assert resp.status_code in {200, 404, 422}

    def test_reliability_needs_data(self):
        resp = client.get("/calibration/reliability?position=QB&stat_col=passing_yards")
        assert resp.status_code in {200, 404, 422}


class TestThresholdRoutes:
    def test_threshold_endpoint(self):
        resp = client.get("/threshold")
        assert resp.status_code in {200, 404, 422}


class TestReportsRoutes:
    def test_reports_list_responds(self):
        resp = client.get("/reports")
        assert resp.status_code in {200, 404}


class TestBrierComparisonEndpoint:
    def test_brier_comparison_returns_report(self):
        resp = client.get("/markets/brier-comparison")
        assert resp.status_code == 200
        body = resp.json()
        assert "n_events" in body
        assert "disclaimer" in body
        assert isinstance(body["seasons"], list)

    def test_brier_comparison_with_stat_filter(self):
        resp = client.get("/markets/brier-comparison?stat_col=passing_yards")
        assert resp.status_code == 200
        body = resp.json()
        assert body["stat_col"] == "passing_yards"

    def test_brier_comparison_with_provider_filter(self):
        resp = client.get("/markets/brier-comparison?market_provider=kalshi")
        assert resp.status_code == 200
        body = resp.json()
        assert body["market_provider"] == "kalshi"

    def test_brier_comparison_no_events_returns_nones(self):
        resp = client.get("/markets/brier-comparison?stat_col=field_goals_made")
        assert resp.status_code == 200
        body = resp.json()
        assert body["n_events"] == 0
        assert body["model_brier"] is None


class TestGameContextEndpoints:
    def test_game_script_returns_200(self):
        resp = client.get("/projections/game-script?team=KC&opponent=LV&point_spread=-7")
        assert resp.status_code == 200
        body = resp.json()
        assert "win_probability" in body
        assert "expected_game_script" in body
        assert 0.0 < body["win_probability"] < 1.0

    def test_game_script_favored_above_fifty(self):
        resp = client.get("/projections/game-script?team=KC&opponent=LV&point_spread=-14")
        body = resp.json()
        assert body["win_probability"] > 0.5

    def test_game_context_returns_200(self):
        resp = client.get("/projections/game-context?team=BUF&opponent=NYJ&point_spread=-3&wind_mph=25")
        assert resp.status_code == 200
        body = resp.json()
        assert "qb_multiplier" in body
        assert "wr_multiplier" in body
        assert "rb_multiplier" in body
        assert "weather_impact_level" in body

    def test_game_context_dome_no_weather(self):
        resp = client.get("/projections/game-context?team=NO&opponent=TB&is_dome=true")
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_dome"]
        assert body["weather_impact_level"] == "none"


DEMO_SLATE = [
    {"player_id": f"P{i:02d}", "player_name": f"Player {i}", "position": pos,
     "team": f"T{i%8:02d}", "salary": 4000, "projected_points": pts - i * 0.1}
    for i, (pos, pts) in enumerate([
        # QB x2, RB x4, WR x5, TE x3, DST x3 — fixed salary avoids cap issues
        ("QB", 24), ("QB", 22),
        ("RB", 15), ("RB", 14), ("RB", 13), ("RB", 12),
        ("WR", 13), ("WR", 12), ("WR", 11), ("WR", 10), ("WR", 9),
        ("TE", 11), ("TE", 10), ("TE", 9),
        ("DST", 9), ("DST", 8), ("DST", 7),
    ])
]  # 9 slots × $4,000 = $36,000 — well under $50k cap


class TestOptimizerEndpoints:
    def test_lineup_returns_200(self):
        resp = client.post("/optimizer/lineup", json=DEMO_SLATE)
        assert resp.status_code == 200
        body = resp.json()
        assert "players" in body
        assert "total_projected_points" in body
        assert "disclaimer" in body

    def test_lineup_valid(self):
        resp = client.post("/optimizer/lineup", json=DEMO_SLATE)
        body = resp.json()
        assert body["is_valid"], body.get("validation_error")

    def test_lineup_nine_players(self):
        resp = client.post("/optimizer/lineup", json=DEMO_SLATE)
        body = resp.json()
        if body["is_valid"]:
            assert len(body["players"]) == 9

    def test_slate_summary_returns_200(self):
        resp = client.post("/optimizer/slate-summary", json=DEMO_SLATE)
        assert resp.status_code == 200
        body = resp.json()
        assert "total_players" in body
        assert "by_position" in body


class TestAdjustedProjectionEndpoint:
    def test_adjusted_projection_returns_200(self):
        resp = client.post(
            "/projections/adjusted-projection",
            json={
                "player_id": "P01",
                "position": "WR",
                "base_projection": 15.0,
                "team": "KC",
                "opponent": "LV",
                "point_spread": -7.0,
                "injury_designation": "questionable",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "adjusted_projection" in body
        assert "multipliers" in body
        assert "total_multiplier" in body

    def test_out_designation_zeroes_projection(self):
        resp = client.post(
            "/projections/adjusted-projection",
            json={"player_id": "P01", "position": "WR", "base_projection": 20.0, "injury_designation": "out"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert abs(body["adjusted_projection"]) < 0.01

    def test_dome_weather_multiplier(self):
        resp = client.post(
            "/projections/adjusted-projection",
            json={"player_id": "P01", "position": "QB", "base_projection": 20.0, "is_dome": True},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["multipliers"]["weather"] == pytest.approx(1.0)


class TestWeeklySummaryReport:
    def test_weekly_summary_returns_200(self):
        resp = client.get("/reports/weekly-summary?season=2024&week=10")
        assert resp.status_code == 200
        body = resp.json()
        assert "matchups" in body
        assert "season" in body and body["season"] == 2024
        assert "week" in body and body["week"] == 10
        assert len(body["matchups"]) > 0

    def test_weekly_summary_matchup_has_multipliers(self):
        resp = client.get("/reports/weekly-summary?season=2024&week=10")
        body = resp.json()
        m = body["matchups"][0]
        assert "qb_multiplier" in m
        assert "wr_multiplier" in m
        assert "rb_multiplier" in m
        assert 0.5 < m["qb_multiplier"] < 1.5

    def test_weekly_summary_has_disclaimer(self):
        resp = client.get("/reports/weekly-summary")
        body = resp.json()
        assert "disclaimer" in body
        assert len(body["disclaimer"]) > 20


class TestThresholdWithInjury:
    def test_threshold_prob_with_injury_designation(self):
        resp = client.get(
            "/threshold/prob?player_id=X&stat_col=passing_yards"
            "&threshold=249.5&season=2023&week=10&injury_designation=questionable"
        )
        # 404 expected (no data) but schema must include new fields if 200
        assert resp.status_code in {200, 404}
        if resp.status_code == 200:
            body = resp.json()
            assert "prob_conditional" in body
            assert "prob_adjusted" in body
            assert "play_probability" in body
            assert "injury_designation" in body
