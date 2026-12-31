"use client";

import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface SeasonCoverage {
  season: number;
  n_rows: number;
  n_weeks: number;
  n_players: number;
  is_complete: boolean;
  warnings: string;
  missing_cols: string;
}

interface DataQualityResponse {
  seasons: SeasonCoverage[];
  total_rows: number;
  cached_path: string;
}

export default function DataQualityPage() {
  const { data, isLoading, isError } = useQuery<DataQualityResponse>({
    queryKey: ["data-quality"],
    queryFn: () => fetch(`${API_BASE}/data-quality`).then((r) => r.json()),
    retry: false,
  });

  const seasons = data?.seasons ?? [];
  const sorted = [...seasons].sort((a, b) => a.season - b.season);
  const complete = seasons.filter((s) => s.is_complete).length;
  const incomplete = seasons.length - complete;

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Data Quality</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Season completeness validation. Green = all checks pass.
        </div>
      </div>

      {isError && (
        <div className="card" style={{ color: "var(--warn)", padding: 24 }}>
          Backend not reachable or no data cached. Run:{" "}
          <code>uv run python scripts/update_historical_data.py</code>
        </div>
      )}

      {data && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginBottom: 24 }}>
            <div className="metric-card">
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Total Seasons</div>
              <div style={{ fontSize: 20, fontWeight: 700 }}>{seasons.length}</div>
            </div>
            <div className="metric-card">
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Complete</div>
              <div style={{ fontSize: 20, fontWeight: 700, color: "var(--good)" }}>{complete}</div>
            </div>
            <div className="metric-card">
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Incomplete</div>
              <div style={{ fontSize: 20, fontWeight: 700, color: incomplete > 0 ? "var(--bad)" : "var(--text-muted)" }}>{incomplete}</div>
            </div>
            <div className="metric-card">
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Total Rows</div>
              <div style={{ fontSize: 20, fontWeight: 700 }}>{data.total_rows.toLocaleString()}</div>
            </div>
          </div>

          <div className="card" style={{ padding: 0, marginBottom: 20 }}>
            <Plot
              data={[
                {
                  x: sorted.map((s) => String(s.season)),
                  y: sorted.map((s) => s.n_rows),
                  type: "bar",
                  name: "Rows",
                  marker: { color: sorted.map((s) => s.is_complete ? "#2ecc71" : "#e74c3c"), opacity: 0.75 },
                },
              ]}
              layout={{
                paper_bgcolor: "transparent",
                plot_bgcolor: "#1a1a2e",
                font: { color: "#e0e0e0", size: 11 },
                xaxis: { title: "Season", gridcolor: "#2a3a5e" },
                yaxis: { title: "Row Count", gridcolor: "#2a3a5e" },
                margin: { t: 16, r: 16, b: 50, l: 70 },
                height: 260,
                showlegend: false,
              }}
              config={{ displayModeBar: false, responsive: true }}
              style={{ width: "100%" }}
            />
          </div>

          <div className="card" style={{ padding: 0 }}>
            <div style={{ padding: "10px 16px", borderBottom: "1px solid var(--border)", fontSize: 12, color: "var(--text-muted)" }}>
              Cached: {data.cached_path}
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Season</th>
                  <th style={{ textAlign: "right" }}>Rows</th>
                  <th style={{ textAlign: "right" }}>Weeks</th>
                  <th style={{ textAlign: "right" }}>Players</th>
                  <th>Status</th>
                  <th>Warnings</th>
                  <th>Missing Cols</th>
                </tr>
              </thead>
              <tbody>
                {[...sorted].reverse().map((s) => (
                  <tr key={s.season}>
                    <td style={{ fontWeight: 600 }}>{s.season}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{s.n_rows.toLocaleString()}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{s.n_weeks}</td>
                    <td style={{ textAlign: "right" }}>{s.n_players.toLocaleString()}</td>
                    <td>
                      <span style={{
                        fontSize: 11, fontWeight: 700, padding: "2px 6px", borderRadius: 4,
                        background: s.is_complete ? "rgba(46,204,113,0.15)" : "rgba(231,76,60,0.15)",
                        color: s.is_complete ? "var(--good)" : "var(--bad)",
                      }}>
                        {s.is_complete ? "OK" : "Issues"}
                      </span>
                    </td>
                    <td style={{ fontSize: 11, color: "var(--warn)" }}>{s.warnings || "—"}</td>
                    <td style={{ fontSize: 11, color: "var(--text-muted)" }}>{s.missing_cols || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {isLoading && <div style={{ color: "var(--text-muted)" }}>Loading…</div>}
    </div>
  );
}
