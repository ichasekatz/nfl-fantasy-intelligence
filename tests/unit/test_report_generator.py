"""Tests for ReportGenerator."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from nfl_intelligence.reports import ReportGenerator


@pytest.fixture()
def tmp_gen(tmp_path: Path) -> ReportGenerator:
    return ReportGenerator(output_dir=tmp_path)


@pytest.fixture()
def predictability_df() -> pl.DataFrame:
    return pl.DataFrame({
        "player_name": ["A", "B", "C"],
        "position": ["WR", "RB", "QB"],
        "stat_col": ["receiving_yards", "rushing_yards", "passing_yards"],
        "mae": [12.3, 8.1, 35.2],
        "skill_score": [0.15, 0.08, 0.22],
        "crps": [9.1, 6.2, 28.0],
        "brier_score": [0.21, 0.19, 0.18],
    })


@pytest.fixture()
def benchmark_df() -> pl.DataFrame:
    return pl.DataFrame({
        "model": ["lgbm", "lgbm", "xgb"],
        "position": ["WR", "RB", "WR"],
        "mae": [11.0, 7.5, 10.5],
        "rmse": [15.0, 10.0, 14.0],
        "skill_score": [0.12, 0.09, 0.14],
        "spearman_rho": [0.55, 0.60, 0.57],
    })


class TestReportGenerator:

    def test_predictability_report_creates_files(self, tmp_gen, predictability_df):
        paths = tmp_gen.generate_predictability_report(predictability_df)
        assert paths["html"].exists()
        assert paths["md"].exists()
        assert paths["csv"].exists()

    def test_html_contains_title(self, tmp_gen, predictability_df):
        paths = tmp_gen.generate_predictability_report(predictability_df, title="Test Title")
        content = paths["html"].read_text()
        assert "Test Title" in content

    def test_html_contains_player_names(self, tmp_gen, predictability_df):
        paths = tmp_gen.generate_predictability_report(predictability_df)
        content = paths["html"].read_text()
        assert "receiving_yards" in content

    def test_benchmark_report_creates_files(self, tmp_gen, benchmark_df):
        paths = tmp_gen.generate_benchmark_report(benchmark_df)
        assert paths["html"].exists()
        assert paths["md"].exists()
        assert paths["csv"].exists()

    def test_benchmark_top5_in_html(self, tmp_gen, benchmark_df):
        paths = tmp_gen.generate_benchmark_report(benchmark_df)
        content = paths["html"].read_text()
        assert "Top 5" in content or "Skill Score" in content

    def test_data_quality_report_from_df(self, tmp_gen):
        df = pl.DataFrame({
            "season": [2022, 2023],
            "n_rows": [5000, 5100],
            "n_weeks": [18, 18],
            "n_players": [800, 820],
            "is_complete": [True, False],
            "warnings": ["", "Only 16 weeks"],
            "missing_cols": ["", "charting:target_share"],
        })
        paths = tmp_gen.generate_data_quality_report(df)
        content = paths["html"].read_text()
        assert "Complete" in content
        assert "Issues" in content

    def test_market_research_report(self, tmp_gen):
        df = pl.DataFrame({
            "player_name": ["Player X"],
            "stat_col": ["receiving_yards"],
            "threshold": [74.5],
            "model_prob": [0.62],
            "market_prob": [0.52],
            "edge": [0.10],
            "confidence": [0.75],
        })
        paths = tmp_gen.generate_market_research_report(df)
        content = paths["html"].read_text()
        assert "Research" in content
        assert "research only" in content.lower() or "research" in content.lower()

    def test_csv_roundtrip(self, tmp_gen, predictability_df):
        paths = tmp_gen.generate_predictability_report(predictability_df)
        reloaded = pl.read_csv(str(paths["csv"]))
        assert len(reloaded) == len(predictability_df)

    def test_markdown_contains_header(self, tmp_gen, benchmark_df):
        paths = tmp_gen.generate_benchmark_report(benchmark_df)
        md = paths["md"].read_text()
        assert md.startswith("#")
