"use client";

import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface DataQualityResponse {
  seasons: {
    season: number;
    n_rows: number;
    n_weeks: number;
    n_players: number;
    is_complete: boolean;
    warnings: string;
    missing_cols: string;
  }[];
}

export default function HistoricalPage() {
  const { data, isLoading, isError } = useQuery<DataQualityResponse>({
    queryKey: ["data-quality"],
    queryFn: () => fetch(`${API_BASE}/data-quality`).then((r) => r.json()),
    retry: false,
  });

  const seasons = data?.seasons ?? [];
  const sortedSeasons = [...seasons].sort((a, b) => a.season - b.season);

  const seasonLabels = sortedSeasons.map((s) => String(s.season));
  const playerCounts = sortedSeasons.map((s) => s.n_players);
  const rowCounts = sortedSeasons.map((s) => s.n_rows);
  const completeness = sortedSeasons.map((s) => (s.is_complete ? 1 : 0));

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Historical Data Explorer</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Coverage across all available NFL seasons. Run <code>update_historical_data.py</code> to populate.
        </div>
      </div>

      {isError && (
        <div className="card" style={{ marginBottom: 20, padding: 20 }}>
          <div style={{ color: "var(--warn)", marginBottom: 8 }}>Data quality endpoint not available.</div>
          <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
            Check backend logs or run: <code>uv run python scripts/update_historical_data.py</code>
          </div>
        </div>
      )}

      {seasons.length > 0 && (
        <>
          {/* Coverage chart */}
          <div className="card" style={{ padding: 0, marginBottom: 20 }}>
            <div style={{ padding: "10px 16px", borderBottom: "1px solid var(--border)", fontWeight: 600, fontSize: 14 }}>
              Season Coverage
            </div>
            <Plot
              data={[
                {
                  x: seasonLabels,
                  y: playerCounts,
                  type: "bar",
                  name: "Distinct Players",
                  marker: { color: completeness.map((c) => c ? "#4ECDC4" : "#FF6B35") },
                },
              ]}
              layout={{
                paper_bgcolor: "transparent",
                plot_bgcolor: "#1a1a2e",
                font: { color: "#e0e0e0", size: 11 },
                xaxis: { title: "Season", gridcolor: "#2a3a5e" },
                yaxis: { title: "Distinct Players", gridcolor: "#2a3a5e" },
                legend: { bgcolor: "rgba(0,0,0,0)" },
                margin: { t: 16, r: 16, b: 50, l: 70 },
                height: 280,
              }}
              config={{ displayModeBar: false, responsive: true }}
              style={{ width: "100%" }}
            />
          </div>

          {/* Season table */}
          <div className="card" style={{ padding: 0 }}>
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
                {sortedSeasons.reverse().map((s) => (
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
                        {s.is_complete ? "Complete" : "Incomplete"}
                      </span>
                    </td>
                    <td style={{ fontSize: 11, color: "var(--warn)", maxWidth: 200 }}>{s.warnings || "—"}</td>
                    <td style={{ fontSize: 11, color: "var(--text-muted)", maxWidth: 200 }}>{s.missing_cols || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {seasons.length === 0 && !isLoading && !isError && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          No season data found. Run the data pipeline to populate.
        </div>
      )}
    </div>
  );
}
