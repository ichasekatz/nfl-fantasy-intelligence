"use client";

import { useState, useMemo } from "react";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

function seededRandom(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    return ((s >>> 0) / 0xffffffff);
  };
}

function gaussianRandom(rng: () => number, mu: number, sigma: number): number {
  const u1 = Math.max(rng(), 1e-10);
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return Math.max(0, mu + sigma * z);
}

function choleskyDecompose(corr: number[][]): number[][] | null {
  const n = corr.length;
  const L: number[][] = Array.from({ length: n }, () => Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = corr[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (s <= 0) return null;
        L[i][j] = Math.sqrt(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  return L;
}

function correlatedSims(
  players: { name: string; mean: number; std: number }[],
  corrMatrix: number[][],
  nSims: number,
  seed: number
): number[][] {
  const rng = seededRandom(seed);
  const n = players.length;
  const L = choleskyDecompose(corrMatrix);
  const results: number[][] = players.map(() => [] as number[]);

  for (let s = 0; s < nSims; s++) {
    // Independent standard normals
    const z = Array.from({ length: n }, () => {
      const u1 = Math.max(rng(), 1e-10);
      const u2 = rng();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    });
    // Correlate via Cholesky
    for (let i = 0; i < n; i++) {
      let corr_z = 0;
      if (L) {
        for (let k = 0; k <= i; k++) corr_z += L[i][k] * z[k];
      } else {
        corr_z = z[i];
      }
      const val = Math.max(0, players[i].mean + players[i].std * corr_z);
      results[i].push(val);
    }
  }
  return results;
}

const COLORS = ["#4ECDC4", "#FF6B35", "#A8E063", "#FFD700", "#9B59B6"];
const N_SIMS = 15_000;

const PRESET_STACKS = [
  {
    label: "QB + WR Stack",
    players: [
      { name: "QB (passing)", mean: 265, std: 55 },
      { name: "WR1 (receiving)", mean: 75, std: 32 },
      { name: "WR2 (receiving)", mean: 50, std: 25 },
    ],
    corr: [
      [1.0, 0.45, 0.30],
      [0.45, 1.0, 0.10],
      [0.30, 0.10, 1.0],
    ],
  },
  {
    label: "RB Workhorse",
    players: [
      { name: "RB (rushing)", mean: 85, std: 35 },
      { name: "RB (receiving)", mean: 25, std: 18 },
    ],
    corr: [
      [1.0, 0.25],
      [0.25, 1.0],
    ],
  },
  {
    label: "Shootout Combo",
    players: [
      { name: "QB pass yds", mean: 300, std: 65 },
      { name: "Opp QB pass yds", mean: 285, std: 60 },
      { name: "WR1 rec yds", mean: 85, std: 38 },
    ],
    corr: [
      [1.0, 0.35, 0.50],
      [0.35, 1.0, 0.15],
      [0.50, 0.15, 1.0],
    ],
  },
];

export default function CorrelatedPage() {
  const [preset, setPreset] = useState(0);
  const p = PRESET_STACKS[preset];

  const sims = useMemo(
    () => correlatedSims(p.players, p.corr, N_SIMS, 2026),
    [preset]
  );

  const totals = sims[0].map((_, i) => sims.reduce((acc, arr) => acc + arr[i], 0));

  function pct(arr: number[], q: number): number {
    const sorted = [...arr].sort((a, b) => a - b);
    return sorted[Math.floor(q * sorted.length)];
  }

  return (
    <div style={{ padding: "24px", maxWidth: "1000px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Correlated Event Explorer
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Monte Carlo simulation with Gaussian copula correlation. Player outcomes are NOT independent —
        this tool models joint distributions via Cholesky decomposition.
      </p>

      {/* Preset selector */}
      <div style={{ display: "flex", gap: "10px", marginBottom: "20px", flexWrap: "wrap" }}>
        {PRESET_STACKS.map((s, i) => (
          <button
            key={i}
            onClick={() => setPreset(i)}
            style={{
              padding: "7px 14px",
              borderRadius: "16px",
              border: "1px solid var(--border)",
              background: preset === i ? "var(--accent)" : "var(--bg-secondary)",
              color: preset === i ? "white" : "var(--text-muted)",
              cursor: "pointer",
              fontSize: "13px",
              fontWeight: preset === i ? 600 : 400,
            }}
          >
            {s.label}
          </button>
        ))}
      </div>

      {/* Correlation matrix */}
      <div className="card mb-6">
        <div className="text-sm font-semibold mb-3" style={{ color: "var(--text-secondary)" }}>
          Correlation Matrix
        </div>
        <table style={{ borderCollapse: "collapse", fontSize: "13px" }}>
          <thead>
            <tr>
              <th style={{ padding: "6px 12px", color: "var(--text-muted)" }}></th>
              {p.players.map((pl, i) => (
                <th key={i} style={{ padding: "6px 12px", color: "var(--text-muted)", fontWeight: 500 }}>
                  {pl.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {p.players.map((pl, i) => (
              <tr key={i}>
                <td style={{ padding: "6px 12px", color: "var(--text-secondary)", fontWeight: 500 }}>{pl.name}</td>
                {p.corr[i].map((c, j) => {
                  const intensity = Math.abs(c);
                  const bg = c === 1 ? "rgba(88,166,255,0.15)" :
                    c > 0 ? `rgba(78,205,196,${intensity * 0.5})` :
                      `rgba(255,107,53,${intensity * 0.5})`;
                  return (
                    <td key={j} style={{ padding: "6px 12px", textAlign: "center", background: bg, borderRadius: "4px", color: "var(--text-primary)", fontWeight: i === j ? 700 : 400 }}>
                      {c.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Per-player histograms */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "16px", marginBottom: "16px" }}>
        {p.players.map((pl, i) => (
          <div key={i} className="card">
            <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>{pl.name}</div>
            <div style={{ display: "flex", gap: "16px", marginBottom: "8px" }}>
              {[
                ["Median", pct(sims[i], 0.5).toFixed(0)],
                ["P10", pct(sims[i], 0.1).toFixed(0)],
                ["P90", pct(sims[i], 0.9).toFixed(0)],
              ].map(([lbl, val]) => (
                <div key={lbl}>
                  <div className="text-xs" style={{ color: "var(--text-muted)" }}>{lbl}</div>
                  <div className="font-bold" style={{ color: COLORS[i] }}>{val}</div>
                </div>
              ))}
            </div>
            <Plot
              data={[{ type: "histogram", x: sims[i], nbinsx: 30, marker: { color: COLORS[i], opacity: 0.7 } }]}
              layout={{
                height: 160,
                paper_bgcolor: "transparent",
                plot_bgcolor: "transparent",
                font: { color: "#c9d1d9", size: 10 },
                xaxis: { gridcolor: "#30363d" },
                yaxis: { gridcolor: "#30363d" },
                margin: { t: 5, b: 30, l: 35, r: 5 },
                showlegend: false,
              }}
              config={{ displayModeBar: false }}
              style={{ width: "100%" }}
            />
          </div>
        ))}
      </div>

      {/* Total distribution */}
      <div className="card">
        <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
          Stack Total Distribution
          <span className="text-xs font-normal ml-2" style={{ color: "var(--text-muted)" }}>
            Correlated via Gaussian copula ({N_SIMS.toLocaleString()} simulations)
          </span>
        </div>
        <div style={{ display: "flex", gap: "24px", marginBottom: "12px" }}>
          {[
            ["Mean", (totals.reduce((a, b) => a + b, 0) / totals.length).toFixed(0)],
            ["P10", pct(totals, 0.1).toFixed(0)],
            ["Median", pct(totals, 0.5).toFixed(0)],
            ["P90", pct(totals, 0.9).toFixed(0)],
          ].map(([lbl, val]) => (
            <div key={lbl}>
              <div className="text-xs" style={{ color: "var(--text-muted)" }}>{lbl}</div>
              <div className="font-bold text-lg" style={{ color: "var(--text-primary)" }}>{val}</div>
            </div>
          ))}
        </div>
        <Plot
          data={[{ type: "histogram", x: totals, nbinsx: 40, marker: { color: "#A8E063", opacity: 0.75 } }]}
          layout={{
            height: 220,
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            font: { color: "#c9d1d9", size: 11 },
            xaxis: { title: "Combined Stat Total", gridcolor: "#30363d" },
            yaxis: { title: "Count", gridcolor: "#30363d" },
            margin: { t: 10, b: 50, l: 55, r: 10 },
          }}
          config={{ displayModeBar: false }}
          style={{ width: "100%" }}
        />
      </div>

      <div className="text-xs mt-4" style={{ color: "var(--text-muted)" }}>
        Correlations shown are illustrative presets. Real historical correlations from the pipeline differ per matchup.
        This tool is for lineup construction research, not trading advice.
      </div>
    </div>
  );
}
