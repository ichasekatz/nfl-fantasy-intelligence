"use client";

import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface MetricRow {
  position?: string;
  stat_col?: string;
  model?: string;
  season?: number;
  mae?: number;
  rmse?: number;
  skill_score?: number;
  spearman_rho?: number;
  n_predictions?: number;
  [key: string]: unknown;
}

export default function ModelPerformancePage() {
  const { data, isLoading, isError } = useQuery<{ results: MetricRow[]; source: string }>({
    queryKey: ["metrics"],
    queryFn: () => fetch(`${API_BASE}/metrics`).then((r) => r.json()),
    retry: false,
  });

  const rows = data?.results ?? [];

  const positions = [...new Set(rows.map((r) => r.position).filter(Boolean))];
  const models = [...new Set(rows.map((r) => r.model).filter(Boolean))];

  const fmtNum = (v: unknown, dec = 3): string => {
    if (v === null || v === undefined) return "—";
    return typeof v === "number" ? v.toFixed(dec) : String(v);
  };

  const colorSkill = (v: number | undefined): string => {
    if (v === undefined) return "var(--text-muted)";
    if (v > 0.1) return "var(--good)";
    if (v > 0) return "var(--accent-teal)";
    return "var(--bad)";
  };

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Model Performance Laboratory</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Out-of-sample evaluation metrics from walk-forward backtesting.
          Requires pipeline output: <code>uv run python scripts/run_comprehensive_benchmark.py</code>
        </div>
      </div>

      {isLoading && <div style={{ color: "var(--text-muted)" }}>Loading…</div>}

      {isError && (
        <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
          No pipeline results found. Run <code>scripts/run_comprehensive_benchmark.py</code> to generate metrics.
        </div>
      )}

      {data && rows.length === 0 && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          No results data. Run the benchmark pipeline first.
        </div>
      )}

      {rows.length > 0 && (
        <>
          {/* Summary cards */}
          <div style={{ display: "grid", gridTemplateColumns: `repeat(${Math.min(positions.length + models.length, 5)}, 1fr)`, gap: 12, marginBottom: 24 }}>
            <div className="metric-card">
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Total Evaluations</div>
              <div style={{ fontSize: 20, fontWeight: 700 }}>{rows.length.toLocaleString()}</div>
            </div>
            <div className="metric-card">
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Positions</div>
              <div style={{ fontSize: 20, fontWeight: 700 }}>{positions.join(", ") || "?"}</div>
            </div>
            <div className="metric-card">
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Models Compared</div>
              <div style={{ fontSize: 20, fontWeight: 700 }}>{models.length}</div>
            </div>
            <div className="metric-card">
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Best Avg Skill</div>
              <div style={{ fontSize: 20, fontWeight: 700, color: "var(--accent-teal)" }}>
                {fmtNum(Math.max(...rows.map((r) => Number(r.skill_score) || 0)))}
              </div>
            </div>
          </div>

          <div className="card" style={{ padding: 0 }}>
            <div style={{ padding: "10px 16px", borderBottom: "1px solid var(--border)", fontSize: 12, color: "var(--text-muted)" }}>
              {rows.length} evaluations · Source: {data?.source}
            </div>
            <div style={{ maxHeight: 600, overflowY: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    {["position", "stat_col", "model", "season", "n_predictions", "mae", "rmse", "skill_score", "spearman_rho"].map((col) => (
                      <th key={col} style={{ textAlign: col === "mae" || col === "rmse" || col === "skill_score" || col === "spearman_rho" || col === "n_predictions" ? "right" : "left" }}>
                        {col.replace(/_/g, " ")}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r, i) => (
                    <tr key={i}>
                      <td>{String(r.position ?? "?")}</td>
                      <td style={{ fontSize: 12, color: "var(--text-muted)" }}>{String(r.stat_col ?? "?")}</td>
                      <td style={{ fontSize: 12 }}>{String(r.model ?? "?")}</td>
                      <td style={{ color: "var(--text-muted)" }}>{String(r.season ?? "?")}</td>
                      <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{fmtNum(r.n_predictions, 0)}</td>
                      <td style={{ textAlign: "right" }}>{fmtNum(r.mae, 1)}</td>
                      <td style={{ textAlign: "right" }}>{fmtNum(r.rmse, 1)}</td>
                      <td style={{ textAlign: "right", fontWeight: 700, color: colorSkill(r.skill_score as number) }}>
                        {fmtNum(r.skill_score)}
                      </td>
                      <td style={{ textAlign: "right" }}>{fmtNum(r.spearman_rho)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* Methodology */}
      <div className="card" style={{ marginTop: 20, fontSize: 13, color: "var(--text-secondary)" }}>
        <div style={{ fontWeight: 600, marginBottom: 8 }}>Evaluation Methodology</div>
        <ul style={{ margin: 0, paddingLeft: 20, lineHeight: 1.8 }}>
          <li>Walk-forward backtesting: train on seasons 1…N-2, validate on N-1, test on N</li>
          <li>Skill score = 1 − MAE / baseline_MAE (expanding season-average as baseline)</li>
          <li>All metrics computed on held-out test seasons only (no training or validation data)</li>
          <li>CRPS uses Gaussian predictive distribution with σ = residual std</li>
          <li>Brier score computed for binary P(Y &gt; median) event</li>
        </ul>
      </div>
    </div>
  );
}
