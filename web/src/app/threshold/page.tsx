"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";
import { useCurrentSeason } from "@/lib/useCurrentSeason";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const STAT_OPTIONS = [
  { value: "passing_yards", label: "Passing Yards", defaults: [199.5, 224.5, 249.5, 274.5, 299.5] },
  { value: "rushing_yards", label: "Rushing Yards", defaults: [49.5, 74.5, 99.5, 124.5] },
  { value: "receiving_yards", label: "Receiving Yards", defaults: [49.5, 74.5, 99.5, 124.5] },
  { value: "receptions", label: "Receptions", defaults: [3.5, 4.5, 5.5, 6.5, 7.5] },
  { value: "targets", label: "Targets", defaults: [4.5, 5.5, 6.5, 7.5, 8.5] },
  { value: "fantasy_points_hppr", label: "Fantasy Pts (HPPR)", defaults: [9.5, 14.5, 19.5, 24.5] },
];

interface ThresholdResult {
  threshold: number;
  direction: string;
  prob: number;
  mean: number;
  std: number;
  n_historical_games: number;
  warning?: string;
}

interface BatchResponse {
  player_id: string;
  player_name: string;
  stat_col: string;
  season: number;
  week: number;
  results: ThresholdResult[];
}

export default function ThresholdPage() {
  const currentSeason = useCurrentSeason();
  const [playerId, setPlayerId] = useState("");
  const [statCol, setStatCol] = useState("receiving_yards");
  const [direction, setDirection] = useState("over");
  const [customThresholds, setCustomThresholds] = useState("");
  const [submitted, setSubmitted] = useState<{ id: string; stat: string; dir: string } | null>(null);

  const statDef = STAT_OPTIONS.find((s) => s.value === statCol);
  const defaultThresholds = statDef?.defaults ?? [49.5, 74.5, 99.5];
  const thresholds = customThresholds.trim()
    ? customThresholds.split(",").map((t) => parseFloat(t.trim())).filter(Number.isFinite)
    : defaultThresholds;

  const { data, isLoading, error } = useQuery<BatchResponse>({
    queryKey: ["threshold/batch", submitted],
    queryFn: async () => {
      if (!submitted) throw new Error("not submitted");
      const res = await fetch(`${API_BASE}/threshold/batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          player_id: submitted.id,
          stat_col: submitted.stat,
          season: currentSeason.season,
          week: currentSeason.week,
          thresholds,
          direction: submitted.dir,
        }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail ?? "API error");
      }
      return res.json();
    },
    enabled: !!submitted,
    retry: false,
  });

  const probColor = (p: number) =>
    p >= 0.65 ? "#4ECDC4" : p >= 0.45 ? "#FFD700" : "#FF6B35";

  return (
    <div style={{ padding: "24px", maxWidth: "900px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Threshold Probability Calculator
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Compute P(stat {">"} threshold) from historical distribution. Research use only — not betting advice.
      </p>

      {/* Controls */}
      <div className="card mb-6" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
        <div style={{ display: "flex", gap: "12px", flexWrap: "wrap" }}>
          <div style={{ flex: "1 1 220px" }}>
            <label className="text-xs font-medium mb-1 block" style={{ color: "var(--text-muted)" }}>
              Player ID (GSIS)
            </label>
            <input
              className="w-full text-sm"
              style={{
                background: "var(--bg-tertiary)",
                border: "1px solid var(--border)",
                borderRadius: "6px",
                padding: "8px 10px",
                color: "var(--text-primary)",
              }}
              placeholder="e.g. 00-0033873"
              value={playerId}
              onChange={(e) => setPlayerId(e.target.value)}
            />
          </div>

          <div style={{ flex: "1 1 180px" }}>
            <label className="text-xs font-medium mb-1 block" style={{ color: "var(--text-muted)" }}>
              Stat
            </label>
            <select
              className="w-full text-sm"
              style={{
                background: "var(--bg-tertiary)",
                border: "1px solid var(--border)",
                borderRadius: "6px",
                padding: "8px 10px",
                color: "var(--text-primary)",
              }}
              value={statCol}
              onChange={(e) => setStatCol(e.target.value)}
            >
              {STAT_OPTIONS.map((s) => (
                <option key={s.value} value={s.value}>{s.label}</option>
              ))}
            </select>
          </div>

          <div style={{ flex: "0 0 120px" }}>
            <label className="text-xs font-medium mb-1 block" style={{ color: "var(--text-muted)" }}>
              Direction
            </label>
            <select
              className="w-full text-sm"
              style={{
                background: "var(--bg-tertiary)",
                border: "1px solid var(--border)",
                borderRadius: "6px",
                padding: "8px 10px",
                color: "var(--text-primary)",
              }}
              value={direction}
              onChange={(e) => setDirection(e.target.value)}
            >
              <option value="over">Over</option>
              <option value="under">Under</option>
            </select>
          </div>
        </div>

        <div>
          <label className="text-xs font-medium mb-1 block" style={{ color: "var(--text-muted)" }}>
            Thresholds (comma-separated, or leave blank for defaults)
          </label>
          <input
            className="w-full text-sm"
            style={{
              background: "var(--bg-tertiary)",
              border: "1px solid var(--border)",
              borderRadius: "6px",
              padding: "8px 10px",
              color: "var(--text-primary)",
            }}
            placeholder={defaultThresholds.join(", ")}
            value={customThresholds}
            onChange={(e) => setCustomThresholds(e.target.value)}
          />
        </div>

        <button
          onClick={() => setSubmitted({ id: playerId, stat: statCol, dir: direction })}
          disabled={!playerId.trim()}
          style={{
            background: playerId.trim() ? "var(--accent)" : "var(--bg-tertiary)",
            color: "white",
            border: "none",
            borderRadius: "6px",
            padding: "10px 20px",
            cursor: playerId.trim() ? "pointer" : "not-allowed",
            fontWeight: 600,
            alignSelf: "flex-start",
          }}
        >
          Calculate
        </button>
      </div>

      {/* Results */}
      {isLoading && <div style={{ color: "var(--text-muted)" }}>Computing probabilities…</div>}
      {error && (
        <div style={{ color: "#FF6B35", padding: "12px", background: "rgba(255,107,53,0.1)", borderRadius: "6px" }}>
          {(error as Error).message}
        </div>
      )}

      {data && (
        <>
          <div className="card mb-6">
            <div className="mb-3">
              <span className="font-bold" style={{ color: "var(--text-primary)" }}>{data.player_name}</span>
              <span className="text-sm ml-2" style={{ color: "var(--text-muted)" }}>
                · {data.stat_col} · {data.season} W{data.week}
              </span>
            </div>
            {data.results[0]?.warning && (
              <div className="text-xs mb-3" style={{ color: "#FFD700" }}>
                ⚠ {data.results[0].warning}
              </div>
            )}

            {/* Bar chart */}
            <Plot
              data={[
                {
                  type: "bar",
                  x: data.results.map((r) => `${r.direction === "over" ? ">" : "<"} ${r.threshold}`),
                  y: data.results.map((r) => r.prob),
                  marker: { color: data.results.map((r) => probColor(r.prob)) },
                  text: data.results.map((r) => `${(r.prob * 100).toFixed(1)}%`),
                  textposition: "outside",
                },
              ]}
              layout={{
                height: 280,
                paper_bgcolor: "transparent",
                plot_bgcolor: "transparent",
                font: { color: "#c9d1d9" },
                yaxis: { range: [0, 1.05], title: "Probability", gridcolor: "#30363d" },
                xaxis: { gridcolor: "#30363d" },
                margin: { t: 20, b: 60, l: 50, r: 20 },
              }}
              config={{ displayModeBar: false }}
              style={{ width: "100%" }}
            />
          </div>

          {/* Table */}
          <div className="card">
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "13px" }}>
              <thead>
                <tr style={{ borderBottom: "1px solid var(--border)" }}>
                  {["Line", "P(stat)", "Model Mean", "Model Std", "Historical Games"].map((h) => (
                    <th key={h} style={{ padding: "8px 12px", textAlign: "right", color: "var(--text-muted)", fontWeight: 500, whiteSpace: "nowrap" }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.results.map((r, i) => (
                  <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                    <td style={{ padding: "8px 12px", textAlign: "right", color: "var(--text-primary)" }}>
                      {r.direction === "over" ? ">" : "<"} {r.threshold}
                    </td>
                    <td style={{ padding: "8px 12px", textAlign: "right", fontWeight: 700, color: probColor(r.prob) }}>
                      {(r.prob * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: "8px 12px", textAlign: "right", color: "var(--text-secondary)" }}>
                      {r.mean.toFixed(1)}
                    </td>
                    <td style={{ padding: "8px 12px", textAlign: "right", color: "var(--text-secondary)" }}>
                      {r.std.toFixed(1)}
                    </td>
                    <td style={{ padding: "8px 12px", textAlign: "right", color: "var(--text-muted)" }}>
                      {r.n_historical_games}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="text-xs mt-4" style={{ color: "var(--text-muted)" }}>
            Probabilities computed from Gaussian fit to historical EWM-weighted observations.
            Model mean and std may differ from market-implied distributions. Research use only.
          </div>
        </>
      )}
    </div>
  );
}
