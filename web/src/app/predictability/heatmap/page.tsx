"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type ContextDim =
  | "coverage_bucket"
  | "blitz_bucket"
  | "opp_rank_quartile"
  | "week_bucket"
  | "stadium_type"
  | "rest_bucket";

const DIM_LABELS: Record<ContextDim, string> = {
  coverage_bucket: "Coverage Type",
  blitz_bucket: "Blitz Rate",
  opp_rank_quartile: "Opponent Quality",
  week_bucket: "Week of Season",
  stadium_type: "Stadium Type",
  rest_bucket: "Rest Advantage",
};

interface HeatmapRow {
  player_name: string;
  stat_col: string;
  context_dim: string;
  context_value: string;
  n_obs: number;
  mae: number;
  skill_score: number;
  bias: number;
  is_reliable: boolean;
}

interface HeatmapResponse {
  rows: HeatmapRow[];
  stat_col: string;
  context_dim: string;
}

const STAT_COLS = [
  "receiving_yards", "rushing_yards", "passing_yards",
  "receptions", "targets", "fantasy_points_hppr",
];

export default function PredictabilityHeatmapPage() {
  const [statCol, setStatCol] = useState("receiving_yards");
  const [contextDim, setContextDim] = useState<ContextDim>("coverage_bucket");
  const [showUnreliable, setShowUnreliable] = useState(false);

  const { data, isLoading, isError } = useQuery<HeatmapResponse>({
    queryKey: ["heatmap", statCol, contextDim],
    queryFn: () =>
      fetch(`${API_BASE}/predictability/heatmap?stat_col=${statCol}&context_dim=${contextDim}`).then((r) => {
        if (!r.ok) throw new Error("Not found");
        return r.json();
      }),
    retry: false,
  });

  const rows = (data?.rows ?? []).filter((r) => showUnreliable || r.is_reliable);

  const players = [...new Set(rows.map((r) => r.player_name))].sort();
  const contexts = [...new Set(rows.map((r) => r.context_value))].sort();

  // Build matrix for heatmap: rows=players, cols=context_values
  const zMatrix = players.map((p) =>
    contexts.map((c) => {
      const cell = rows.find((r) => r.player_name === p && r.context_value === c);
      return cell ? cell.skill_score : null;
    })
  );

  const hasData = rows.length > 0;

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Conditional Predictability Heatmap</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Skill score by player × game context. Green = model beats baseline, red = worse than baseline.
          Requires prediction history data.
        </div>
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap", alignItems: "center" }}>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Stat</div>
          <select className="input-field" value={statCol} onChange={(e) => setStatCol(e.target.value)}>
            {STAT_COLS.map((s) => <option key={s} value={s}>{s.replace(/_/g, " ")}</option>)}
          </select>
        </div>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Context Dimension</div>
          <select className="input-field" value={contextDim} onChange={(e) => setContextDim(e.target.value as ContextDim)}>
            {(Object.keys(DIM_LABELS) as ContextDim[]).map((d) => (
              <option key={d} value={d}>{DIM_LABELS[d]}</option>
            ))}
          </select>
        </div>
        <label style={{ fontSize: 13, display: "flex", gap: 8, alignItems: "center", marginTop: 16 }}>
          <input type="checkbox" checked={showUnreliable} onChange={(e) => setShowUnreliable(e.target.checked)} />
          Show unreliable cells (n &lt; 10)
        </label>
      </div>

      {isError && (
        <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
          Heatmap endpoint unavailable. Run prediction history pipeline first.
        </div>
      )}

      {!isError && !hasData && !isLoading && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          No data for {statCol} × {DIM_LABELS[contextDim]}.
          Run the benchmark pipeline with predictions saved to generate heatmap data.
        </div>
      )}

      {hasData && (
        <>
          <div className="card" style={{ padding: 0, marginBottom: 20 }}>
            <div style={{ padding: "10px 16px", borderBottom: "1px solid var(--border)", fontWeight: 600, fontSize: 14 }}>
              Skill Score Heatmap — {statCol.replace(/_/g, " ")} by {DIM_LABELS[contextDim]}
            </div>
            <Plot
              data={[{
                z: zMatrix,
                x: contexts,
                y: players,
                type: "heatmap",
                colorscale: [
                  [0, "#e74c3c"],
                  [0.5, "#2a3a5e"],
                  [1, "#2ecc71"],
                ],
                zmid: 0,
                text: zMatrix.map((row) =>
                  row.map((v) => v !== null ? v.toFixed(3) : "—")
                ) as unknown as string[][],
                texttemplate: "%{text}",
                colorbar: { title: "Skill", tickfont: { color: "#e0e0e0" } },
              }]}
              layout={{
                paper_bgcolor: "transparent",
                plot_bgcolor: "#1a1a2e",
                font: { color: "#e0e0e0", size: 11 },
                xaxis: { title: DIM_LABELS[contextDim], gridcolor: "#2a3a5e" },
                yaxis: { title: "Player", autorange: "reversed" },
                margin: { t: 16, r: 80, b: 60, l: 140 },
                height: Math.max(300, players.length * 30 + 80),
              }}
              config={{ displayModeBar: false, responsive: true }}
              style={{ width: "100%" }}
            />
          </div>

          {/* Detail table */}
          <div className="card" style={{ padding: 0 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Player</th>
                  <th>Context</th>
                  <th style={{ textAlign: "right" }}>n</th>
                  <th style={{ textAlign: "right" }}>MAE</th>
                  <th style={{ textAlign: "right" }}>Skill</th>
                  <th style={{ textAlign: "right" }}>Bias</th>
                  <th>Reliable</th>
                </tr>
              </thead>
              <tbody>
                {[...rows].sort((a, b) => b.skill_score - a.skill_score).map((r, i) => (
                  <tr key={i}>
                    <td style={{ fontWeight: 500 }}>{r.player_name}</td>
                    <td style={{ color: "var(--text-muted)", fontSize: 12 }}>{r.context_value}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{r.n_obs}</td>
                    <td style={{ textAlign: "right" }}>{r.mae.toFixed(1)}</td>
                    <td style={{ textAlign: "right", fontWeight: 700, color: r.skill_score > 0 ? "var(--good)" : "var(--bad)" }}>
                      {r.skill_score.toFixed(3)}
                    </td>
                    <td style={{ textAlign: "right", color: r.bias > 0 ? "var(--warn)" : "var(--accent-teal)" }}>
                      {r.bias > 0 ? "+" : ""}{r.bias.toFixed(1)}
                    </td>
                    <td>
                      <span style={{ fontSize: 11, color: r.is_reliable ? "var(--good)" : "var(--text-muted)" }}>
                        {r.is_reliable ? "Yes" : "Low n"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
