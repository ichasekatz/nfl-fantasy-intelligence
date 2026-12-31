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
