"use client";

import { useState, useCallback } from "react";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

interface Player {
  name: string;
  mean: number;
  std: number;
  zero_prob: number;
  color: string;
}

const COLORS = ["#4ECDC4", "#FF6B35", "#A8E063", "#FFD700", "#9B59B6", "#E74C3C"];
const N_SIMS = 20_000;

function gaussianRandom(rng: () => number): (mu: number, sigma: number) => number {
  return (mu, sigma) => {
    const u1 = rng();
    const u2 = rng();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return Math.max(0, mu + sigma * z);
  };
}

function seededRandom(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    return ((s >>> 0) / 0xffffffff);
  };
}

function runSims(players: Player[], n: number, seed = 42): { perPlayer: number[][]; totals: number[] } {
  const rng = seededRandom(seed);
  const draw = gaussianRandom(rng);
  const perPlayer: number[][] = players.map(() => []);
  const totals: number[] = [];

  for (let i = 0; i < n; i++) {
    let total = 0;
    for (let j = 0; j < players.length; j++) {
      const p = players[j];
      const v = rng() < p.zero_prob ? 0 : draw(p.mean, p.std);
      perPlayer[j].push(v);
      total += v;
    }
    totals.push(total);
  }
  return { perPlayer, totals };
}

function percentile(arr: number[], p: number): number {
  const sorted = [...arr].sort((a, b) => a - b);
  const idx = Math.floor(p * sorted.length);
  return sorted[idx];
}

export default function SimulatorPage() {
  const [players, setPlayers] = useState<Player[]>([
    { name: "QB1", mean: 265, std: 50, zero_prob: 0.01, color: COLORS[0] },
    { name: "WR1", mean: 72, std: 28, zero_prob: 0.08, color: COLORS[1] },
    { name: "WR2", mean: 55, std: 22, zero_prob: 0.10, color: COLORS[2] },
    { name: "RB1", mean: 65, std: 25, zero_prob: 0.06, color: COLORS[3] },
  ]);
  const [results, setResults] = useState<{ perPlayer: number[][]; totals: number[] } | null>(null);
  const [running, setRunning] = useState(false);
  const [lineupThreshold, setLineupThreshold] = useState(300);

  const addPlayer = () => {
    if (players.length >= 6) return;
    setPlayers((prev) => [
      ...prev,
      { name: `P${prev.length + 1}`, mean: 60, std: 20, zero_prob: 0.08, color: COLORS[prev.length] },
    ]);
  };

  const updatePlayer = (i: number, field: keyof Player, value: string | number) => {
    setPlayers((prev) => prev.map((p, idx) => (idx === i ? { ...p, [field]: Number(value) } : p)));
  };

  const updatePlayerName = (i: number, v: string) => {
    setPlayers((prev) => prev.map((p, idx) => (idx === i ? { ...p, name: v } : p)));
  };

  const removePlayer = (i: number) => {
    if (players.length <= 1) return;
    setPlayers((prev) => prev.filter((_, idx) => idx !== i));
  };

  const runSimulation = useCallback(() => {
    setRunning(true);
    setTimeout(() => {
      const r = runSims(players, N_SIMS);
      setResults(r);
      setRunning(false);
    }, 50);
  }, [players]);

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Game Simulator</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Monte Carlo simulation with Gaussian marginals. {N_SIMS.toLocaleString()} simulations per run.
          Independent draws — for correlated simulation use the Correlated Events page.
        </div>
      </div>

      {/* Player setup */}
      <div className="card" style={{ marginBottom: 20 }}>
        <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 12 }}>Player Setup</div>
        {players.map((p, i) => (
          <div key={i} style={{ display: "flex", gap: 10, alignItems: "center", marginBottom: 8, flexWrap: "wrap" }}>
            <div style={{ width: 10, height: 10, borderRadius: 2, background: p.color, flexShrink: 0 }} />
            <input className="input-field" style={{ width: 120 }} value={p.name} onChange={(e) => updatePlayerName(i, e.target.value)} />
            <label style={{ fontSize: 12, color: "var(--text-muted)", display: "flex", gap: 6, alignItems: "center" }}>
              μ <input type="number" className="input-field" style={{ width: 75 }} value={p.mean} onChange={(e) => updatePlayer(i, "mean", e.target.value)} />
            </label>
            <label style={{ fontSize: 12, color: "var(--text-muted)", display: "flex", gap: 6, alignItems: "center" }}>
              σ <input type="number" className="input-field" style={{ width: 65 }} value={p.std} onChange={(e) => updatePlayer(i, "std", e.target.value)} />
            </label>
            <label style={{ fontSize: 12, color: "var(--text-muted)", display: "flex", gap: 6, alignItems: "center" }}>
              P(DNP) <input type="number" className="input-field" style={{ width: 60 }} step={0.01} min={0} max={1} value={p.zero_prob} onChange={(e) => updatePlayer(i, "zero_prob", e.target.value)} />
            </label>
            {players.length > 1 && (
              <button className="btn-ghost" style={{ padding: "4px 8px", fontSize: 12 }} onClick={() => removePlayer(i)}>✕</button>
            )}
          </div>
        ))}
        <div style={{ marginTop: 12, display: "flex", gap: 10, alignItems: "center" }}>
          <button className="btn-ghost" onClick={addPlayer} disabled={players.length >= 6}>+ Add Player</button>
          <label style={{ fontSize: 12, color: "var(--text-muted)", display: "flex", gap: 6, alignItems: "center" }}>
            Lineup threshold:
            <input type="number" className="input-field" style={{ width: 80 }} value={lineupThreshold} onChange={(e) => setLineupThreshold(Number(e.target.value))} />
          </label>
          <button className="btn-primary" onClick={runSimulation} disabled={running}>
            {running ? "Running…" : "▶ Run Simulation"}
          </button>
        </div>
      </div>

      {results && (
        <>
          {/* Per-player summary */}
          <div style={{ display: "grid", gridTemplateColumns: `repeat(${Math.min(players.length, 4)}, 1fr)`, gap: 12, marginBottom: 20 }}>
            {players.map((p, i) => {
              const vals = results.perPlayer[i];
              const poverMedian = vals.filter((v) => v > p.mean).length / vals.length;
              return (
                <div key={i} className="metric-card" style={{ borderColor: p.color + "80" }}>
                  <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>{p.name}</div>
                  <div style={{ fontSize: 20, fontWeight: 700, color: p.color }}>{percentile(vals, 0.5).toFixed(1)}</div>
                  <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 4 }}>
                    p10: {percentile(vals, 0.1).toFixed(0)} · p90: {percentile(vals, 0.9).toFixed(0)}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    P(&gt;{p.mean}): {(poverMedian * 100).toFixed(1)}%
                  </div>
                </div>
              );
            })}
          </div>

          {/* Lineup total chart */}
          <div className="card" style={{ padding: 0, marginBottom: 20 }}>
            <div style={{ padding: "10px 16px", borderBottom: "1px solid var(--border)", fontWeight: 600, fontSize: 14 }}>
              Lineup Total Distribution
              <span style={{ marginLeft: 12, fontSize: 13, fontWeight: 400, color: "var(--accent-teal)" }}>
                P(total &gt; {lineupThreshold}) = {((results.totals.filter((v) => v > lineupThreshold).length / results.totals.length) * 100).toFixed(1)}%
              </span>
            </div>
            <Plot
              data={[{
                x: results.totals,
                type: "histogram",
                nbinsx: 60,
                name: "Lineup Total",
                marker: { color: "#4ECDC4", opacity: 0.7 },
              }]}
              layout={{
                paper_bgcolor: "transparent",
                plot_bgcolor: "#1a1a2e",
                font: { color: "#e0e0e0", size: 11 },
                xaxis: { title: "Lineup Total (simulated stat)", gridcolor: "#2a3a5e" },
                yaxis: { title: "Count", gridcolor: "#2a3a5e" },
                shapes: [{ type: "line", x0: lineupThreshold, x1: lineupThreshold, y0: 0, y1: 1, yref: "paper", line: { color: "#FFD700", dash: "dash", width: 2 } }],
                margin: { t: 16, r: 16, b: 50, l: 60 },
                height: 300,
              }}
              config={{ displayModeBar: false, responsive: true }}
              style={{ width: "100%" }}
            />
          </div>

          {/* Individual player histograms */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            {players.map((p, i) => (
              <div key={i} className="card" style={{ padding: 0 }}>
                <Plot
                  data={[{
                    x: results.perPlayer[i],
                    type: "histogram",
                    nbinsx: 40,
                    name: p.name,
                    marker: { color: p.color, opacity: 0.7 },
                  }]}
                  layout={{
                    title: { text: p.name, font: { color: p.color, size: 13 } },
                    paper_bgcolor: "transparent",
                    plot_bgcolor: "#1a1a2e",
                    font: { color: "#e0e0e0", size: 10 },
                    xaxis: { gridcolor: "#2a3a5e" },
                    yaxis: { gridcolor: "#2a3a5e" },
                    margin: { t: 36, r: 10, b: 40, l: 50 },
                    height: 220,
                    showlegend: false,
                  }}
                  config={{ displayModeBar: false, responsive: true }}
                  style={{ width: "100%" }}
                />
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
