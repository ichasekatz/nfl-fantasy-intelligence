"use client";

import { useState, useMemo } from "react";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

function gaussianPDF(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

function gaussianCDF(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  const erf = (v: number) => {
    const t = 1 / (1 + 0.3275911 * Math.abs(v));
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const r = 1 - poly * Math.exp(-v * v);
    return v >= 0 ? r : -r;
  };
  return 0.5 * (1 + erf(z / Math.sqrt(2)));
}

function linspace(lo: number, hi: number, n: number): number[] {
  return Array.from({ length: n }, (_, i) => lo + (i / (n - 1)) * (hi - lo));
}

interface ScenarioParam {
  label: string;
  key: string;
  baseValue: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  description: string;
  effect: (delta: number, base: { mean: number; std: number }) => { mean: number; std: number };
}

const BASE = { mean: 72, std: 28 };

const SCENARIOS: ScenarioParam[] = [
  {
    label: "Target Share",
    key: "targetShare",
    baseValue: 0.25,
    min: 0.05,
    max: 0.50,
    step: 0.01,
    unit: "",
    description: "Player's share of team targets",
    effect: (val, base) => ({
      mean: base.mean * (val / 0.25),
      std: base.std * Math.sqrt(val / 0.25),
    }),
  },
  {
    label: "Opponent CB Rank",
    key: "oppRank",
    baseValue: 16,
    min: 1,
    max: 32,
    step: 1,
    unit: "",
    description: "Opposing CB ranking (1=best, 32=worst)",
    effect: (val, base) => ({
      mean: base.mean * (1 + (val - 16) * 0.015),
      std: base.std,
    }),
  },
  {
    label: "Weather (wind mph)",
    key: "wind",
    baseValue: 0,
    min: 0,
    max: 40,
    step: 1,
    unit: "mph",
    description: "Wind speed — reduces passing efficiency",
    effect: (val, base) => ({
      mean: base.mean * Math.max(0.6, 1 - val * 0.012),
      std: base.std * (1 + val * 0.005),
    }),
  },
  {
    label: "Injury (% healthy)",
    key: "health",
    baseValue: 100,
    min: 50,
    max: 100,
    step: 5,
    unit: "%",
    description: "Player health — affects target volume and production",
    effect: (val, base) => ({
      mean: base.mean * (val / 100),
      std: base.std * (1 + (1 - val / 100) * 0.3),
    }),
  },
  {
    label: "Game Script (spread)",
    key: "spread",
    baseValue: 0,
    min: -14,
    max: 14,
    step: 1,
    unit: "pts",
    description: "Team's spread (positive = favored). Affects pass rate",
    effect: (val, base) => ({
      mean: base.mean * (1 - val * 0.012),
      std: base.std * (1 + Math.abs(val) * 0.005),
    }),
  },
];

const THRESHOLD_LINES = [49.5, 59.5, 74.5, 99.5];

export default function WhatIfPage() {
  const [params, setParams] = useState<Record<string, number>>(
    Object.fromEntries(SCENARIOS.map((s) => [s.key, s.baseValue]))
  );
  const [thresholdLine, setThresholdLine] = useState(74.5);

  const { mean, std } = useMemo(() => {
    let curr = { ...BASE };
    for (const s of SCENARIOS) {
      curr = s.effect(params[s.key], curr);
    }
    return { mean: Math.max(curr.mean, 0.1), std: Math.max(curr.std, 1) };
  }, [params]);

  const baseMean = BASE.mean;
  const baseStd = BASE.std;
  const xs = linspace(0, Math.max(mean + 3 * std, baseMean + 3 * baseStd), 200);
  const pdfAdj = xs.map((x) => gaussianPDF(x, mean, std));
  const pdfBase = xs.map((x) => gaussianPDF(x, baseMean, baseStd));

  const probOver = 1 - gaussianCDF(thresholdLine, mean, std);
  const probOverBase = 1 - gaussianCDF(thresholdLine, baseMean, baseStd);

  return (
    <div style={{ padding: "24px", maxWidth: "1000px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        What-If Analysis
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Adjust scenario parameters to see how they shift the predicted stat distribution.
        Parameters multiply against each other — explore joint effects.
      </p>

      <div style={{ display: "grid", gridTemplateColumns: "340px 1fr", gap: "20px" }}>
        {/* Controls */}
        <div>
          <div className="card mb-4" style={{ padding: "16px" }}>
            <div className="text-sm font-semibold mb-4" style={{ color: "var(--text-secondary)" }}>
              Scenario Parameters
            </div>
            {SCENARIOS.map((s) => (
              <div key={s.key} style={{ marginBottom: "16px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "4px" }}>
                  <span className="text-xs font-medium" style={{ color: "var(--text-primary)" }}>
                    {s.label}
                  </span>
                  <span className="text-xs font-bold" style={{ color: "var(--accent)" }}>
                    {params[s.key]}{s.unit}
                  </span>
                </div>
                <input
                  type="range"
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={params[s.key]}
                  onChange={(e) => setParams((p) => ({ ...p, [s.key]: parseFloat(e.target.value) }))}
                  style={{ width: "100%", accentColor: "var(--accent)" }}
                />
                <div className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>
                  {s.description}
                </div>
              </div>
            ))}

            <button
              onClick={() => setParams(Object.fromEntries(SCENARIOS.map((s) => [s.key, s.baseValue])))}
              style={{
                width: "100%",
                padding: "8px",
                borderRadius: "6px",
                border: "1px solid var(--border)",
                background: "var(--bg-tertiary)",
                color: "var(--text-muted)",
                cursor: "pointer",
                fontSize: "12px",
              }}
            >
              Reset to baseline
            </button>
          </div>

          {/* Threshold selector */}
          <div className="card" style={{ padding: "14px" }}>
            <div className="text-xs font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
              Market Line
            </div>
            <div style={{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
              {THRESHOLD_LINES.map((t) => (
                <button
                  key={t}
                  onClick={() => setThresholdLine(t)}
                  style={{
                    padding: "5px 10px",
                    borderRadius: "12px",
                    border: "1px solid var(--border)",
                    background: thresholdLine === t ? "var(--accent)" : "var(--bg-tertiary)",
                    color: thresholdLine === t ? "white" : "var(--text-muted)",
                    cursor: "pointer",
                    fontSize: "12px",
                  }}
                >
                  {t}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Chart + summary */}
        <div>
          {/* Summary cards */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "10px", marginBottom: "16px" }}>
            {[
              { label: "Adjusted Mean", value: mean.toFixed(1), color: "#4ECDC4" },
              { label: "Adjusted Std", value: std.toFixed(1), color: "var(--text-primary)" },
              {
                label: `P(> ${thresholdLine})`,
                value: `${(probOver * 100).toFixed(1)}%`,
                color: probOver > probOverBase ? "#4ECDC4" : "#FF6B35",
              },
            ].map(({ label, value, color }) => (
              <div key={label} className="card" style={{ textAlign: "center" }}>
                <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>{label}</div>
                <div className="font-bold text-xl" style={{ color }}>{value}</div>
              </div>
            ))}
          </div>

          {/* Baseline delta */}
          <div className="card mb-4" style={{ padding: "12px", display: "flex", gap: "24px" }}>
            <div>
              <div className="text-xs" style={{ color: "var(--text-muted)" }}>vs Baseline Mean</div>
              <div className="font-bold" style={{ color: mean > baseMean ? "#4ECDC4" : "#FF6B35" }}>
                {mean > baseMean ? "+" : ""}{(mean - baseMean).toFixed(1)} yds
              </div>
            </div>
            <div>
              <div className="text-xs" style={{ color: "var(--text-muted)" }}>vs Baseline P(over)</div>
              <div className="font-bold" style={{ color: probOver > probOverBase ? "#4ECDC4" : "#FF6B35" }}>
                {probOver > probOverBase ? "+" : ""}{((probOver - probOverBase) * 100).toFixed(1)}pp
              </div>
            </div>
            <div>
              <div className="text-xs" style={{ color: "var(--text-muted)" }}>Baseline Mean</div>
              <div className="font-bold" style={{ color: "var(--text-muted)" }}>{baseMean}</div>
            </div>
          </div>

          {/* Distribution chart */}
          <div className="card">
            <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
              Predicted Stat Distribution (receiving yards)
            </div>
            <Plot
              data={[
                {
                  type: "scatter",
                  mode: "lines",
                  x: xs,
                  y: pdfBase,
                  line: { color: "#555", dash: "dash", width: 1.5 },
                  name: "Baseline",
                  fill: "tozeroy",
                  fillcolor: "rgba(100,100,100,0.08)",
                },
                {
                  type: "scatter",
                  mode: "lines",
                  x: xs,
                  y: pdfAdj,
                  line: { color: "#4ECDC4", width: 2 },
                  name: "Adjusted",
                  fill: "tozeroy",
                  fillcolor: "rgba(78,205,196,0.18)",
                },
                {
                  type: "scatter",
                  mode: "lines",
                  x: [thresholdLine, thresholdLine],
                  y: [0, Math.max(...pdfAdj, ...pdfBase) * 1.05],
                  line: { color: "#FFD700", dash: "dot", width: 2 },
                  name: `Line (${thresholdLine})`,
                  showlegend: true,
                },
              ]}
              layout={{
                height: 300,
                paper_bgcolor: "transparent",
                plot_bgcolor: "transparent",
                font: { color: "#c9d1d9", size: 11 },
                xaxis: { title: "Receiving Yards", gridcolor: "#30363d" },
                yaxis: { title: "Density", gridcolor: "#30363d" },
                margin: { t: 10, b: 50, l: 55, r: 10 },
                legend: { x: 0.65, y: 1, bgcolor: "transparent" },
              }}
              config={{ displayModeBar: false }}
              style={{ width: "100%" }}
            />
          </div>

          <div className="text-xs mt-3" style={{ color: "var(--text-muted)" }}>
            Baseline: mean={baseMean}, std={baseStd}. Parameters are illustrative — connect real player data via the API for research use.
          </div>
        </div>
      </div>
    </div>
  );
}
