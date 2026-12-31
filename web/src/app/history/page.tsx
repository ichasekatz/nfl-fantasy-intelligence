"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";
import { useCurrentSeason } from "@/lib/useCurrentSeason";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const POSITION_OPTIONS = ["QB", "RB", "WR", "TE", "ALL"];
const STAT_OPTIONS = [
  "fantasy_points_hppr", "passing_yards", "rushing_yards",
  "receiving_yards", "receptions", "targets",
];

interface PredRow {
  player_name: string;
  position: string;
  season: number;
  week: number;
  stat_col: string;
  predicted: number;
  actual: number;
  error: number;
  abs_error: number;
  model: string;
}

interface PredHistoryResponse {
  rows: PredRow[];
  mae: number;
  bias: number;
  n: number;
}

export default function HistoryPage() {
  const currentSeason = useCurrentSeason();
  const [position, setPosition] = useState("WR");
  const [statCol, setStatCol] = useState("receiving_yards");
  const [season, setSeason] = useState<number>(currentSeason.season - 1);

  const { data, isLoading } = useQuery<PredHistoryResponse>({
    queryKey: ["prediction_history", position, statCol, season],
    queryFn: () =>
      fetch(
        `${API_BASE}/predictability/history?` +
          new URLSearchParams({
            position: position === "ALL" ? "" : position,
            stat_col: statCol,
            season: String(season),
          }).toString()
      )
        .then((r) => r.json())
        .catch(() => ({ rows: [], mae: 0, bias: 0, n: 0 })),
    staleTime: 10 * 60 * 1000,
  });

  const rows = data?.rows ?? [];

  return (
    <div style={{ padding: "24px", maxWidth: "1100px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Prediction History
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Walk-forward prediction accuracy over past seasons. No look-ahead bias.
      </p>

      {/* Controls */}
      <div style={{ display: "flex", gap: "12px", flexWrap: "wrap", marginBottom: "20px" }}>
        {POSITION_OPTIONS.map((p) => (
          <button
            key={p}
            onClick={() => setPosition(p)}
            style={{
              padding: "6px 14px",
              borderRadius: "16px",
              border: "1px solid var(--border)",
              background: position === p ? "var(--accent)" : "var(--bg-secondary)",
              color: position === p ? "white" : "var(--text-muted)",
              cursor: "pointer",
              fontSize: "13px",
              fontWeight: position === p ? 600 : 400,
            }}
          >
            {p}
          </button>
        ))}

        <select
          style={{
            background: "var(--bg-secondary)",
            border: "1px solid var(--border)",
            borderRadius: "8px",
            padding: "6px 12px",
            color: "var(--text-primary)",
            fontSize: "13px",
          }}
          value={statCol}
          onChange={(e) => setStatCol(e.target.value)}
        >
          {STAT_OPTIONS.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>

        <select
          style={{
            background: "var(--bg-secondary)",
            border: "1px solid var(--border)",
            borderRadius: "8px",
            padding: "6px 12px",
            color: "var(--text-primary)",
            fontSize: "13px",
          }}
          value={season}
          onChange={(e) => setSeason(Number(e.target.value))}
        >
          {[2022, 2023, 2024, 2025].map((y) => (
            <option key={y} value={y}>{y}</option>
          ))}
        </select>
      </div>

      {/* Summary cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "12px", marginBottom: "20px" }}>
        {[
          { label: "MAE", value: data ? data.mae.toFixed(2) : "—" },
          { label: "Bias", value: data ? data.bias.toFixed(2) : "—" },
          { label: "Predictions", value: data ? data.n.toLocaleString() : "—" },
        ].map(({ label, value }) => (
          <div key={label} className="card" style={{ textAlign: "center" }}>
            <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>{label}</div>
            <div className="font-bold text-xl" style={{ color: "var(--text-primary)" }}>{value}</div>
          </div>
        ))}
      </div>

      {isLoading && <div style={{ color: "var(--text-muted)" }}>Loading prediction history…</div>}

      {rows.length > 0 && (
        <>
          {/* Scatter: predicted vs actual */}
          <div className="card mb-6">
            <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
              Predicted vs Actual
            </div>
            <Plot
              data={[
                {
                  type: "scatter",
                  mode: "markers",
                  x: rows.map((r) => r.predicted),
                  y: rows.map((r) => r.actual),
                  marker: { color: "rgba(78,205,196,0.5)", size: 5 },
                  text: rows.map((r) => r.player_name),
                  hovertemplate: "%{text}: pred=%{x:.1f} actual=%{y:.1f}<extra></extra>",
                },
                {
                  type: "scatter",
                  mode: "lines",
                  x: [0, Math.max(...rows.map((r) => Math.max(r.predicted, r.actual))) * 1.05],
                  y: [0, Math.max(...rows.map((r) => Math.max(r.predicted, r.actual))) * 1.05],
                  line: { color: "#FF6B35", dash: "dash", width: 1 },
                  showlegend: false,
                },
              ]}
              layout={{
                height: 300,
                paper_bgcolor: "transparent",
                plot_bgcolor: "transparent",
                font: { color: "#c9d1d9", size: 11 },
                xaxis: { title: "Predicted", gridcolor: "#30363d" },
                yaxis: { title: "Actual", gridcolor: "#30363d" },
                margin: { t: 10, b: 50, l: 55, r: 10 },
              }}
              config={{ displayModeBar: false }}
              style={{ width: "100%" }}
            />
          </div>

          {/* Error distribution */}
          <div className="card mb-6">
            <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
              Error Distribution (Predicted − Actual)
            </div>
            <Plot
              data={[
                {
                  type: "histogram",
                  x: rows.map((r) => r.error),
                  nbinsx: 30,
                  marker: { color: "#4ECDC4", opacity: 0.75 },
                },
              ]}
              layout={{
                height: 220,
                paper_bgcolor: "transparent",
                plot_bgcolor: "transparent",
                font: { color: "#c9d1d9", size: 11 },
                xaxis: { title: "Prediction Error", gridcolor: "#30363d" },
                yaxis: { title: "Count", gridcolor: "#30363d" },
                margin: { t: 10, b: 50, l: 55, r: 10 },
              }}
              config={{ displayModeBar: false }}
              style={{ width: "100%" }}
            />
          </div>

          {/* Table */}
          <div className="card">
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px" }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid var(--border)" }}>
                    {["Player", "Pos", "Wk", "Predicted", "Actual", "Error", "|Error|", "Model"].map((h) => (
                      <th key={h} style={{ padding: "8px 10px", textAlign: "right", color: "var(--text-muted)", fontWeight: 500 }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.slice(0, 100).map((r, i) => (
                    <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                      <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-primary)" }}>{r.player_name}</td>
                      <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.position}</td>
                      <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.week}</td>
                      <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-secondary)" }}>{r.predicted.toFixed(1)}</td>
                      <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-secondary)" }}>{r.actual.toFixed(1)}</td>
                      <td style={{ padding: "7px 10px", textAlign: "right", color: r.error > 0 ? "#4ECDC4" : "#FF6B35" }}>{r.error.toFixed(1)}</td>
                      <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-secondary)" }}>{r.abs_error.toFixed(1)}</td>
                      <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.model}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {!isLoading && rows.length === 0 && (
        <div className="card" style={{ textAlign: "center", padding: "40px", color: "var(--text-muted)" }}>
          No prediction history cached. Run the full pipeline to generate walk-forward predictions.
        </div>
      )}
    </div>
  );
}
