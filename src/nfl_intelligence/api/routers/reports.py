"""Reports router — generate and download research reports.

Endpoints:
  GET  /reports/list           — list available generated reports
  POST /reports/predictability — generate predictability report and return download URL
  POST /reports/calibration    — generate calibration report
  POST /reports/market         — generate market discrepancy report
  GET  /reports/download/{name}/{ext} — stream a report file
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir, reports_root

router = APIRouter(prefix="/reports", tags=["reports"])

_REPORT_DIR = reports_root


def _rep_dir() -> Path:
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    return _REPORT_DIR


class ReportFile(BaseModel):
    name: str
    ext: str
    size_kb: float
    url: str


class ReportListResponse(BaseModel):
    reports: list[ReportFile]


class ReportGenerateResult(BaseModel):
    name: str
    files: list[str]
    message: str


@router.get("/list", response_model=ReportListResponse)
async def list_reports() -> ReportListResponse:
    """List available generated report files."""
    rep_dir = _rep_dir()
    files = []
    for path in sorted(rep_dir.iterdir()):
        if path.suffix in (".html", ".md", ".csv", ".pdf") and path.is_file():
            size_kb = round(path.stat().st_size / 1024, 1)
            files.append(
                ReportFile(
                    name=path.stem,
                    ext=path.suffix.lstrip("."),
                    size_kb=size_kb,
                    url=f"/reports/download/{path.stem}/{path.suffix.lstrip('.')}",
                )
            )
    return ReportListResponse(reports=files)


@router.get("/download/{name}/{ext}")
async def download_report(name: str, ext: str) -> FileResponse:
    """Stream a report file for download.

    Args:
        name: Report stem (e.g. predictability_report).
        ext: File extension without dot (html, md, csv).
    """
    rep_dir = _rep_dir()
    # Sanitize to prevent path traversal
    safe_name = "".join(c for c in name if c.isalnum() or c in "_-")
    safe_ext = "".join(c for c in ext if c.isalnum())
    path = rep_dir / f"{safe_name}.{safe_ext}"
    if not path.exists():
        from fastapi import HTTPException
        raise HTTPException(404, detail=f"Report not found: {safe_name}.{safe_ext}")

    media_types = {"html": "text/html", "md": "text/markdown", "csv": "text/csv", "pdf": "application/pdf"}
    return FileResponse(
        path=str(path),
        media_type=media_types.get(safe_ext, "application/octet-stream"),
        filename=path.name,
    )


@router.post("/predictability", response_model=ReportGenerateResult)
async def generate_predictability_report(
    position: Annotated[str, Query()] = "WR",
    season: Annotated[int | None, Query()] = None,
) -> ReportGenerateResult:
    """Generate predictability report from walk-forward prediction data.

    Args:
        position: Player position.
        season: Optional season filter.
    """
    import polars as pl
    from nfl_intelligence.evaluation.predictability_leaderboard import build_full_leaderboard
    from nfl_intelligence.reports.generator import ReportGenerator

    path = processed_dir / f"wf_preds_{position.lower()}.parquet"
    if not path.exists():
        return ReportGenerateResult(
            name="predictability_report",
            files=[],
            message=f"No walk-forward predictions found for {position}. Run model training first.",
        )

    df = pl.read_parquet(str(path))
    if season and "season" in df.columns:
        df = df.filter(pl.col("season") == season)

    stat_cols = [c.replace("pred_", "", 1) for c in df.columns if c.startswith("pred_") and not c.endswith("_std") and c[5:] in df.columns]
    rows = build_full_leaderboard(df, stat_cols)
    if not rows:
        return ReportGenerateResult(name="predictability_report", files=[], message="No data to report.")

    pred_df = pl.DataFrame(rows)
    gen = ReportGenerator(output_dir=_rep_dir())
    result_paths = gen.generate_predictability_report(pred_df)

    return ReportGenerateResult(
        name="predictability_report",
        files=[str(p) for p in result_paths.values()],
        message=f"Generated for {position}, {len(rows)} player-stat rows.",
    )


@router.post("/calibration", response_model=ReportGenerateResult)
async def generate_calibration_report_endpoint(
    position: Annotated[str, Query()] = "WR",
) -> ReportGenerateResult:
    """Generate prediction calibration report.

    Args:
        position: Player position.
    """
    import polars as pl
    from nfl_intelligence.calibration.conformal import evaluate_coverage
    from nfl_intelligence.reports.generator import ReportGenerator

    stat_cols_map = {
        "WR": ["receiving_yards", "receptions", "targets"],
        "RB": ["rushing_yards", "receptions", "receiving_yards"],
        "QB": ["passing_yards", "passing_tds"],
        "TE": ["receiving_yards", "receptions"],
    }
    stat_cols = stat_cols_map.get(position.upper(), ["receiving_yards"])

    path = processed_dir / f"wf_preds_{position.lower()}.parquet"
    if not path.exists():
        return ReportGenerateResult(name="calibration_report", files=[], message=f"No predictions for {position}.")

    df = pl.read_parquet(str(path))
    rows = []
    for sc in stat_cols:
        pred_col = f"pred_{sc}"
        if pred_col not in df.columns or sc not in df.columns:
            continue
        df_clean = df.filter(pl.col(pred_col).is_not_null() & pl.col(sc).is_not_null())
        if len(df_clean) < 10:
            continue
        y_true = df_clean[sc].to_numpy().astype(float)
        y_pred = df_clean[pred_col].to_numpy().astype(float)
        import numpy as np
        sigma = np.abs(y_true - y_pred).mean()
        from scipy import stats as scipy_stats
        for alpha in (0.10, 0.20, 0.50):
            z = float(scipy_stats.norm.ppf(1 - alpha / 2))
            lower = y_pred - z * sigma
            upper = y_pred + z * sigma
            cov = evaluate_coverage(y_true, lower, upper, nominal_coverage=1 - alpha)
            rows.append({
                "position": position,
                "stat_col": sc,
                "alpha": alpha,
                "nominal_coverage": 1 - alpha,
                "empirical_coverage": cov["empirical_coverage"],
                "avg_width": cov["avg_width"],
                "coverage_error": cov["coverage_error"],
                "n_points": len(df_clean),
            })

    gen = ReportGenerator(output_dir=_rep_dir())
    result_paths = gen.generate_calibration_report(rows)
    return ReportGenerateResult(
        name="calibration_report",
        files=[str(p) for p in result_paths.values()],
        message=f"Generated calibration report for {position}, {len(rows)} rows.",
    )


class GameContextSummary(BaseModel):
    team: str
    opponent: str
    point_spread: float
    win_probability: float
    game_script: str
    temperature_f: float | None = None
    wind_mph: float | None = None
    is_dome: bool = False
    weather_impact: str = "none"
    qb_multiplier: float
    wr_multiplier: float
    rb_multiplier: float
    k_multiplier: float


class WeeklySummaryReport(BaseModel):
    season: int
    week: int
    generated_at: str
    matchups: list[GameContextSummary]
    disclaimer: str


@router.get("/weekly-summary", response_model=WeeklySummaryReport)
async def get_weekly_summary(
    season: Annotated[int, Query(ge=1999, le=2030)] = 2024,
    week: Annotated[int, Query(ge=1, le=22)] = 1,
    temperature_f: Annotated[float, Query(description="Default temperature °F for outdoor games")] = 55.0,
    wind_mph: Annotated[float, Query(description="Default wind speed mph")] = 8.0,
) -> WeeklySummaryReport:
    """Comprehensive pre-game weekly summary report.

    Returns game-context adjustments (game script + weather multipliers)
    for all matchups defined in the request. When no schedule data is
    available, returns a demonstration set of matchups using provided
    weather defaults.

    This endpoint is a pure-computation research tool — it does not
    pull live schedule data, it uses the spread and weather inputs
    provided to illustrate the adjustment framework.

    Args:
        season: NFL season.
        week: Week number.
        temperature_f: Default outdoor game temperature in °F.
        wind_mph: Default outdoor wind speed in mph.
    """
    import datetime
    from nfl_intelligence.schedule.game_script import build_game_script_adjustment, apply_game_script_to_projection
    from nfl_intelligence.weather.impact import WeatherConditions, compute_weather_adjustment, apply_weather_to_projection

    # Demonstration matchup slate with realistic spreads
    demo_matchups = [
        ("KC", "LV", -10.5, False),
        ("BUF", "MIA", -6.5, False),
        ("PHI", "DAL", -3.5, False),
        ("SF", "LAR", -7.0, True),   # SoFi dome
        ("BAL", "CLE", -9.0, False),
        ("DET", "GB", -4.0, False),
        ("MIN", "CHI", -5.5, True),   # US Bank dome
        ("CIN", "PIT", -2.5, False),
    ]

    summaries = []
    base = 1.0
    for team, opp, spread, dome in demo_matchups:
        script = build_game_script_adjustment(team=team, opponent=opp, point_spread=spread)
        conds = WeatherConditions(
            temperature_f=temperature_f if not dome else 72.0,
            wind_mph=wind_mph if not dome else 0.0,
            is_dome=dome,
        )
        weather = compute_weather_adjustment(conds)
        summaries.append(GameContextSummary(
            team=team,
            opponent=opp,
            point_spread=spread,
            win_probability=round(script.win_probability, 4),
            game_script=script.expected_game_script,
            temperature_f=temperature_f if not dome else None,
            wind_mph=wind_mph if not dome else None,
            is_dome=dome,
            weather_impact=weather.impact_level,
            qb_multiplier=round(apply_game_script_to_projection(base, "QB", script) * apply_weather_to_projection(base, "QB", weather), 4),
            wr_multiplier=round(apply_game_script_to_projection(base, "WR", script) * apply_weather_to_projection(base, "WR", weather), 4),
            rb_multiplier=round(apply_game_script_to_projection(base, "RB", script) * apply_weather_to_projection(base, "RB", weather), 4),
            k_multiplier=round(apply_game_script_to_projection(base, "K", script) * apply_weather_to_projection(base, "K", weather), 4),
        ))

    return WeeklySummaryReport(
        season=season,
        week=week,
        generated_at=datetime.datetime.utcnow().isoformat() + "Z",
        matchups=summaries,
        disclaimer=(
            "Research platform only. Multipliers are illustrative adjustments based on "
            "historical NFL distributions. Not financial advice. No automated trading."
        ),
    )
