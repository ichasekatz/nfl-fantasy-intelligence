"use client";

import { useState, useCallback } from "react";
import dynamic from "next/dynamic";

// Plotly loaded client-side only (SSR incompatible)
const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

interface PlayerDist {
  name: string;
  mean: number;
  std: number;
  threshold: number;
  color: string;
}

const COLORS = ["#4ECDC4", "#FF6B35", "#A8E063", "#FFD700", "#9B59B6"];

const STAT_DEFAULTS: Record<string, { mean: number; std: number }> = {
  receiving_yards: { mean: 70, std: 28 },
  rushing_yards: { mean: 65, std: 25 },
  passing_yards: { mean: 265, std: 55 },
  receptions: { mean: 5.5, std: 2.5 },
  targets: { mean: 7, std: 3 },
  fantasy_points_hppr: { mean: 12, std: 6 },
};

function gaussianPDF(x: number[], mean: number, std: number): number[] {
  return x.map((xi) => {
    const z = (xi - mean) / std;
    return Math.exp(-0.5 * z * z) / (std * Math.sqrt(2 * Math.PI));
  });
}

function gaussianCDF(x: number, mean: number, std: number): number {
  const z = (x - mean) / std;
  return 0.5 * (1 + erf(z / Math.sqrt(2)));
}

function erf(x: number): number {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const result = 1 - poly * Math.exp(-x * x);
  return x >= 0 ? result : -result;
}

function linspace(lo: number, hi: number, n: number): number[] {
  return Array.from({ length: n }, (_, i) => lo + (i / (n - 1)) * (hi - lo));
}

export default function DistributionsPage() {
  const [players, setPlayers] = useState<PlayerDist[]>([
    { name: "Player A", mean: 70, std: 28, threshold: 60, color: COLORS[0] },
  ]);
  const [stat, setStat] = useState("receiving_yards");
  const [threshold, setThreshold] = useState(60);
  const [view, setView] = useState<"pdf" | "cdf">("pdf");

  const addPlayer = () => {
    if (players.length >= 5) return;
    const defaults = STAT_DEFAULTS[stat] ?? { mean: 60, std: 20 };
    setPlayers((prev) => [
      ...prev,
      {
        name: `Player ${String.fromCharCode(65 + prev.length)}`,
        mean: defaults.mean,
        std: defaults.std,
        threshold,
        color: COLORS[prev.length],
      },
    ]);
  };

  const removePlayer = (i: number) => {
    setPlayers((prev) => prev.filter((_, idx) => idx !== i));
  };

  const updatePlayer = (i: number, field: keyof PlayerDist, value: string | number) => {
    setPlayers((prev) =>
      prev.map((p, idx) => (idx === i ? { ...p, [field]: value } : p))
    );
  };

  const handleStatChange = (s: string) => {
    setStat(s);
    const defaults = STAT_DEFAULTS[s] ?? { mean: 60, std: 20 };
    setThreshold(defaults.mean * 0.85);
    setPlayers((prev) =>
      prev.map((p) => ({ ...p, mean: defaults.mean, std: defaults.std }))
    );
  };

  // Build traces
  const traces = players.map((p) => {
    const lo = Math.max(0, p.mean - 4 * p.std);
    const hi = p.mean + 4 * p.std;
    const x = linspace(lo, hi, 300);
    const y = view === "pdf"
      ? gaussianPDF(x, p.mean, p.std)
      : x.map((xi) => gaussianCDF(xi, p.mean, p.std));

    const rgba = p.color + "26"; // 15% opacity fill
    return {
      x,
      y,
      name: `${p.name} (μ=${p.mean}, σ=${p.std})`,
      type: "scatter" as const,
      mode: "lines" as const,
      line: { color: p.color, width: 2 },
      fill: view === "pdf" ? ("tozeroy" as const) : ("none" as const),
      fillcolor: rgba,
    };
  });

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Probability Distribution Explorer</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Gaussian predictive distributions. σ derived from quantile regression (p10/p90 spread).
        </div>
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap", alignItems: "center" }}>
        <select className="select-field" value={stat} onChange={(e) => handleStatChange(e.target.value)}>
          {Object.keys(STAT_DEFAULTS).map((s) => <option key={s} value={s}>{s}</option>)}
        </select>

        <label style={{ fontSize: 13, color: "var(--text-secondary)", display: "flex", alignItems: "center", gap: 8 }}>
          Threshold:
          <input
            type="number"
            className="input-field"
            style={{ width: 90 }}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
          />
        </label>

        <div style={{ display: "flex", gap: 6 }}>
          {(["pdf", "cdf"] as const).map((v) => (
            <button key={v} className={`chip ${view === v ? "active" : ""}`} onClick={() => setView(v)}>
              {v.toUpperCase()}
            </button>
          ))}
        </div>

        <button className="btn-primary" onClick={addPlayer} disabled={players.length >= 5}>
          + Add Player
        </button>
      </div>

      {/* Player rows */}
      <div className="card" style={{ marginBottom: 20 }}>
        {players.map((p, i) => (
          <div key={i} style={{ display: "flex", gap: 12, alignItems: "center", marginBottom: 10, flexWrap: "wrap" }}>
            <div style={{ width: 10, height: 10, borderRadius: 2, background: p.color, flexShrink: 0 }} />
            <input
              className="input-field"
              style={{ width: 140 }}
              value={p.name}
              onChange={(e) => updatePlayer(i, "name", e.target.value)}
            />
            <label style={{ fontSize: 12, color: "var(--text-muted)", display: "flex", gap: 6, alignItems: "center" }}>
              μ <input type="number" className="input-field" style={{ width: 80 }} value={p.mean}
                  onChange={(e) => updatePlayer(i, "mean", Number(e.target.value))} />
            </label>
            <label style={{ fontSize: 12, color: "var(--text-muted)", display: "flex", gap: 6, alignItems: "center" }}>
              σ <input type="number" className="input-field" style={{ width: 70 }} value={p.std}
                  onChange={(e) => updatePlayer(i, "std", Number(e.target.value))} />
            </label>
            <span style={{ fontSize: 13, color: p.color, fontWeight: 600 }}>
              P(&gt;{threshold}) = {((1 - gaussianCDF(threshold, p.mean, p.std)) * 100).toFixed(1)}%
            </span>
            {players.length > 1 && (
              <button className="btn-ghost" style={{ padding: "4px 8px", fontSize: 12 }} onClick={() => removePlayer(i)}>✕</button>
            )}
          </div>
        ))}
      </div>

      {/* Chart */}
      <div className="card" style={{ padding: 0 }}>
        <Plot
          data={[
            ...traces,
            {
              x: [threshold, threshold],
              y: [0, Math.max(...players.map((p) => {
                const pdf = gaussianPDF([p.mean], p.mean, p.std);
                return pdf[0] * 1.1;
              }))],
              type: "scatter",
              mode: "lines",
              name: `Threshold: ${threshold}`,
              line: { color: "#FFD700", width: 2, dash: "dash" },
            },
          ]}
          layout={{
            paper_bgcolor: "transparent",
            plot_bgcolor: "#1a1a2e",
            font: { color: "#e0e0e0", size: 12 },
            xaxis: { title: stat, gridcolor: "#2a3a5e", zerolinecolor: "#2a3a5e" },
            yaxis: {
              title: view === "pdf" ? "Probability Density" : "P(X ≤ x)",
              gridcolor: "#2a3a5e",
              zerolinecolor: "#2a3a5e",
              tickformat: view === "cdf" ? ".0%" : undefined,
            },
            legend: { bgcolor: "rgba(0,0,0,0)", bordercolor: "transparent" },
            margin: { t: 20, r: 20, b: 50, l: 60 },
            height: 380,
          }}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: "100%" }}
        />
      </div>

      {/* Summary table */}
      <div className="card" style={{ marginTop: 16, padding: 0 }}>
        <table className="data-table">
          <thead>
            <tr>
              <th>Player</th>
              <th style={{ textAlign: "right" }}>Mean (μ)</th>
              <th style={{ textAlign: "right" }}>Std (σ)</th>
              <th style={{ textAlign: "right" }}>p10</th>
              <th style={{ textAlign: "right" }}>p50</th>
              <th style={{ textAlign: "right" }}>p90</th>
              <th style={{ textAlign: "right" }}>P(&gt; {threshold})</th>
              <th style={{ textAlign: "right" }}>P(&lt; {threshold})</th>
            </tr>
          </thead>
          <tbody>
            {players.map((p, i) => {
              const p10 = Math.max(0, p.mean - 1.282 * p.std);
              const p50 = p.mean;
              const p90 = p.mean + 1.282 * p.std;
              const pOver = 1 - gaussianCDF(threshold, p.mean, p.std);
              return (
                <tr key={i}>
                  <td style={{ fontWeight: 500 }}>
                    <span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 2, background: p.color, marginRight: 6 }} />
                    {p.name}
                  </td>
                  <td style={{ textAlign: "right" }}>{p.mean.toFixed(1)}</td>
                  <td style={{ textAlign: "right" }}>{p.std.toFixed(1)}</td>
                  <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{p10.toFixed(1)}</td>
                  <td style={{ textAlign: "right" }}>{p50.toFixed(1)}</td>
                  <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{p90.toFixed(1)}</td>
                  <td style={{ textAlign: "right", color: "var(--accent-teal)", fontWeight: 700 }}>{(pOver * 100).toFixed(1)}%</td>
                  <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{((1 - pOver) * 100).toFixed(1)}%</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
