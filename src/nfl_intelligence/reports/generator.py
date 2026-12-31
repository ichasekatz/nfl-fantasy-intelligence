"""Automated report generator for NFL prediction research.

Generates downloadable HTML, Markdown, and CSV reports from pipeline outputs.
PDF export requires WeasyPrint (optional dependency).

Usage:
    gen = ReportGenerator(output_dir=Path("reports/generated"))
    gen.generate_predictability_report(predictability_df)
    gen.generate_benchmark_report(results_df)
    gen.generate_data_quality_report(season_reports)
"""

from __future__ import annotations

import datetime
import io
from pathlib import Path
from typing import Any

import polars as pl


_TEMPLATE_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0d0d1a; color: #e0e0e0; margin: 0; padding: 32px; }}
  h1   {{ color: #4ECDC4; border-bottom: 1px solid #2a3a5e; padding-bottom: 8px; }}
  h2   {{ color: #9ea8c4; margin-top: 32px; }}
  table{{ width: 100%; border-collapse: collapse; font-size: 13px; margin: 16px 0; }}
  th   {{ background: #1a1a2e; color: #9ea8c4; text-align: left;
         padding: 8px 12px; border-bottom: 2px solid #2a3a5e; }}
  td   {{ padding: 7px 12px; border-bottom: 1px solid #1a2040; }}
  tr:hover td {{ background: #1a2a3a; }}
  .meta{{ color: #6b7a99; font-size: 12px; margin-bottom: 24px; }}
  .good{{ color: #2ecc71; font-weight: 600; }}
  .bad {{ color: #e74c3c; font-weight: 600; }}
  .warn{{ color: #f39c12; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="meta">Generated {ts} · NFL Fantasy Intelligence Engine</div>
"""

_TEMPLATE_FOOT = "</body></html>"


def _now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M UTC")


def _df_to_html(df: pl.DataFrame, num_cols: list[str] | None = None) -> str:
    """Convert Polars DataFrame to styled HTML table."""
    num_cols = num_cols or []
    rows = df.to_dicts()
    cols = df.columns
    header = "".join(f"<th>{c}</th>" for c in cols)
    body_rows = []
    for row in rows:
        cells = []
        for c in cols:
            v = row[c]
            cls = "num" if c in num_cols else ""
            if isinstance(v, float):
                cells.append(f'<td class="{cls}">{v:.4f}</td>')
            elif v is None:
                cells.append(f'<td class="{cls}">—</td>')
            else:
                cells.append(f'<td class="{cls}">{v}</td>')
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def _df_to_markdown(df: pl.DataFrame) -> str:
    """Convert Polars DataFrame to Markdown table."""
    cols = df.columns
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for row in df.to_dicts():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            elif v is None:
                cells.append("—")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


class ReportGenerator:
    """Generate HTML, Markdown, and CSV reports from pipeline outputs.

    Args:
        output_dir: Directory for generated report files.
    """

    def __init__(self, output_dir: Path | str = "reports/generated") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _write(self, stem: str, html: str, md: str, df: pl.DataFrame) -> dict[str, Path]:
        """Write HTML, Markdown, CSV, and optionally PDF versions of a report."""
        paths: dict[str, Path] = {}

        html_path = self.output_dir / f"{stem}.html"
        html_path.write_text(html, encoding="utf-8")
        paths["html"] = html_path

        md_path = self.output_dir / f"{stem}.md"
        md_path.write_text(md, encoding="utf-8")
        paths["md"] = md_path

        csv_path = self.output_dir / f"{stem}.csv"
        df.write_csv(str(csv_path))
        paths["csv"] = csv_path

        # PDF via weasyprint (optional)
        try:
            import weasyprint  # type: ignore[import]
            pdf_path = self.output_dir / f"{stem}.pdf"
            weasyprint.HTML(string=html).write_pdf(str(pdf_path))
            paths["pdf"] = pdf_path
        except Exception:
            pass  # PDF unavailable — not a failure

        return paths

    def generate_pdf_from_html(self, html: str, stem: str) -> Path | None:
        """Generate a PDF from raw HTML using weasyprint.

        Args:
            html: HTML string to render.
            stem: Output filename stem (no extension).

        Returns:
            Path to PDF file, or None if weasyprint unavailable.
        """
        try:
            import weasyprint
            pdf_path = self.output_dir / f"{stem}.pdf"
            weasyprint.HTML(string=html).write_pdf(str(pdf_path))
            return pdf_path
        except Exception:
            return None

    def generate_predictability_report(
        self,
        df: pl.DataFrame,
        title: str = "Predictability Research Report",
    ) -> dict[str, Path]:
        """Generate predictability leaderboard report.

        Args:
            df: DataFrame with player predictability metrics.
            title: Report title.

        Returns:
            Dict mapping format -> output path.
        """
        num_cols = ["skill_score", "mae", "rmse", "crps", "brier_score", "wis", "spearman_rho"]
        present_num = [c for c in num_cols if c in df.columns]

        html = _TEMPLATE_HEAD.format(title=title, ts=_now_str())
        html += "<h2>Predictability Leaderboard</h2>"
        html += f"<p>{len(df)} player-stat combinations evaluated.</p>"
        html += _df_to_html(df, num_cols=present_num)
        html += _TEMPLATE_FOOT

        md = f"# {title}\n\n_Generated {_now_str()}_\n\n"
        md += f"## Predictability Leaderboard\n\n{len(df)} player-stat combinations evaluated.\n\n"
        md += _df_to_markdown(df)

        return self._write("predictability_report", html, md, df)

    def generate_benchmark_report(
        self,
        df: pl.DataFrame,
        title: str = "Model Benchmark Report",
    ) -> dict[str, Path]:
        """Generate walk-forward benchmark results report.

        Args:
            df: DataFrame with model evaluation metrics.
            title: Report title.

        Returns:
            Dict mapping format -> output path.
        """
        num_cols = ["mae", "rmse", "skill_score", "spearman_rho", "crps"]
        present_num = [c for c in num_cols if c in df.columns]

        html = _TEMPLATE_HEAD.format(title=title, ts=_now_str())
        html += "<h2>Walk-Forward Benchmark Results</h2>"

        if "skill_score" in df.columns:
            best = df.sort("skill_score", descending=True).head(5)
            html += "<h2>Top 5 Models by Skill Score</h2>"
            html += _df_to_html(best, num_cols=present_num)

        html += "<h2>All Results</h2>"
        html += _df_to_html(df, num_cols=present_num)
        html += _TEMPLATE_FOOT

        md = f"# {title}\n\n_Generated {_now_str()}_\n\n"
        if "skill_score" in df.columns:
            best = df.sort("skill_score", descending=True).head(5)
            md += "## Top 5 Models by Skill Score\n\n" + _df_to_markdown(best) + "\n\n"
        md += "## All Results\n\n" + _df_to_markdown(df)

        return self._write("benchmark_report", html, md, df)

    def generate_data_quality_report(
        self,
        reports: Any,
        title: str = "Data Quality Report",
    ) -> dict[str, Path]:
        """Generate season completeness report.

        Args:
            reports: list[SeasonReport] or pl.DataFrame from report_to_dataframe().
            title: Report title.

        Returns:
            Dict mapping format -> output path.
        """
        if not isinstance(reports, pl.DataFrame):
            from nfl_intelligence.ingestion.season_validation import report_to_dataframe
            df = report_to_dataframe(reports)
        else:
            df = reports

        complete = df.filter(pl.col("is_complete")).height
        total = df.height

        html = _TEMPLATE_HEAD.format(title=title, ts=_now_str())
        html += f"<h2>{complete}/{total} seasons complete</h2>"

        def _status_cell(v: bool) -> str:
            cls, label = ("good", "Complete") if v else ("bad", "Issues")
            return f'<td class="{cls}">{label}</td>'

        rows_html = []
        for row in df.to_dicts():
            cells = (
                f"<td>{row['season']}</td>"
                f'<td class="num">{row["n_rows"]:,}</td>'
                f'<td class="num">{row["n_weeks"]}</td>'
                f'<td class="num">{row["n_players"]:,}</td>'
                + _status_cell(row["is_complete"])
                + f'<td class="warn">{row["warnings"] or "—"}</td>'
                f'<td>{row["missing_cols"] or "—"}</td>'
            )
            rows_html.append(f"<tr>{cells}</tr>")

        html += (
            "<table><thead><tr>"
            "<th>Season</th><th>Rows</th><th>Weeks</th><th>Players</th>"
            "<th>Status</th><th>Warnings</th><th>Missing Cols</th>"
            "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table>"
        )
        html += _TEMPLATE_FOOT

        md = f"# {title}\n\n_Generated {_now_str()}_\n\n"
        md += f"{complete}/{total} seasons complete.\n\n"
        md += _df_to_markdown(df)

        return self._write("data_quality_report", html, md, df)

    def generate_market_research_report(
        self,
        discrepancies: pl.DataFrame,
        title: str = "Market Research Report",
    ) -> dict[str, Path]:
        """Generate market discrepancy research report.

        Args:
            discrepancies: DataFrame with market vs model comparison rows.
            title: Report title.

        Returns:
            Dict mapping format -> output path.
        """
        num_cols = ["model_prob", "market_prob", "edge", "confidence"]
        present_num = [c for c in num_cols if c in discrepancies.columns]

        pos_edge = discrepancies.filter(pl.col("edge") > 0).height if "edge" in discrepancies.columns else 0

        html = _TEMPLATE_HEAD.format(title=title, ts=_now_str())
        html += f"<p>{pos_edge} contracts with positive model edge (research only — not trading advice).</p>"
        html += "<div class='warn'><strong>Research platform only.</strong> Statistical edge does not guarantee profit. "
        html += "No automated real-money trading. No fabricated quotes.</div>"
        html += "<h2>Market Discrepancies</h2>"
        html += _df_to_html(discrepancies, num_cols=present_num)
        html += _TEMPLATE_FOOT

        md = f"# {title}\n\n_Generated {_now_str()}_\n\n"
        md += "> **Research only.** Statistical edge ≠ guaranteed profit. No automated trading.\n\n"
        md += _df_to_markdown(discrepancies)

        return self._write("market_research_report", html, md, discrepancies)

    def generate_calibration_report(
        self,
        calibration_rows: list[dict],
        title: str = "Prediction Calibration Report",
    ) -> dict[str, Path]:
        """Generate calibration / coverage report across positions and stat columns.

        Args:
            calibration_rows: List of dicts with keys: position, stat_col,
                alpha, nominal_coverage, empirical_coverage, avg_width, q_hat,
                coverage_error, n_points.
            title: Report title.

        Returns:
            Dict with 'html', 'md', 'csv' Path keys.
        """
        if not calibration_rows:
            return {}

        df = pl.DataFrame(calibration_rows)
        num_cols = [c for c in df.columns if df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.UInt32)]

        html = _TEMPLATE_HEAD.format(title=title, ts=_now_str())
        html += "<p>Empirical coverage of prediction intervals across positions and stat categories.</p>"
        html += "<p class='warn'>A well-calibrated 90% interval should contain the true value ~90% of the time.</p>"
        html += "<h2>Coverage by Position / Stat</h2>"
        html += _df_to_html(df, num_cols=num_cols)
        html += _TEMPLATE_FOOT

        md = f"# {title}\n\n_Generated {_now_str()}_\n\n"
        md += "> Well-calibrated 90% intervals contain the true value ≥90% of the time.\n\n"
        md += _df_to_markdown(df)

        return self._write("calibration_report", html, md, df)
