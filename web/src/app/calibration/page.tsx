"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const POSITIONS = ["QB", "RB", "WR", "TE"];
const STAT_COLS: Record<string, string[]> = {
  QB: ["passing_yards", "passing_tds", "rushing_yards", "fantasy_points"],
  RB: ["rushing_yards", "rushing_tds", "receptions", "receiving_yards", "fantasy_points"],
  WR: ["receiving_yards", "receptions", "receiving_tds", "targets", "fantasy_points"],
  TE: ["receiving_yards", "receptions", "receiving_tds", "targets", "fantasy_points"],
};

interface ConformalResult {
  alpha: number;
  q_hat: number;
  n_calib: number;
  coverage_target: number;
  empirical_coverage: number | null;
  avg_interval_width: number | null;
  note: string;
}

interface ReliabilityPoint { bin_center: number; observed_frac: number; count: number; }
interface ReliabilityResult {
  position: string; stat_col: string; n_bins: number;
  points: ReliabilityPoint[]; brier_score: number | null;
}

interface CoverageLevel {
  alpha: number; nominal_coverage: number; empirical_coverage: number;
  avg_width: number; coverage_error: number;
}
interface MultiCoverageResult {
  position: string; stat_col: string; n_points: number; levels: CoverageLevel[];
}

function coverageColor(err: number): string {
  if (Math.abs(err) < 0.03) return "#4ECDC4";
  if (Math.abs(err) < 0.08) return "#FFD700";
  return "#FF6B35";
}

export default function CalibrationPage() {
  const [position, setPosition] = useState("WR");
  const [statCol, setStatCol] = useState("receiving_yards");
  const [alpha, setAlpha] = useState(0.10);

  const statOptions = STAT_COLS[position] ?? STAT_COLS["WR"];

  const conformalQ = useQuery<ConformalResult>({
    queryKey: ["calibration/conformal", position, statCol, alpha],
    queryFn: () =>
      fetch(`${API_BASE}/calibration/conformal?position=${position}&stat_col=${statCol}&alpha=${alpha}`)
        .then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
  });

  const reliability = useQuery<ReliabilityResult>({
    queryKey: ["calibration/reliability", position, statCol],
    queryFn: () =>
      fetch(`${API_BASE}/calibration/reliability?position=${position}&stat_col=${statCol}&n_bins=10`)
        .then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
  });

  const coverage = useQuery<MultiCoverageResult>({
    queryKey: ["calibration/coverage", position, statCol],
    queryFn: () =>
      fetch(`${API_BASE}/calibration/coverage?position=${position}&stat_col=${statCol}`)
        .then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
  });

  const reliabilityPoints = reliability.data?.points ?? [];
  const xs = reliabilityPoints.map((p) => p.bin_center);
  const ys = reliabilityPoints.map((p) => p.observed_frac);

  return (
    <div style={{ padding: "24px", maxWidth: "1100px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Calibration Lab
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Evaluate whether predicted probability intervals actually contain the true value at the claimed rate.
        A well-calibrated 90% interval should contain the true value ~90% of the time.
      </p>

      {/* Filters */}
      <div className="card mb-6" style={{ padding: "14px", display: "flex", gap: "16px", flexWrap: "wrap" }}>
        <div>
          <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Position</div>
          <div style={{ display: "flex", gap: "6px" }}>
            {POSITIONS.map((p) => (
              <button
                key={p}
                onClick={() => { setPosition(p); setStatCol(STAT_COLS[p][0]); }}
                style={{
                  padding: "5px 12px", borderRadius: "12px",
                  border: "1px solid var(--border)",
                  background: position === p ? "var(--accent)" : "var(--bg-tertiary)",
                  color: position === p ? "white" : "var(--text-muted)",
                  cursor: "pointer", fontSize: "12px",
                }}
              >{p}</button>
            ))}
          </div>
        </div>
        <div>
          <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Stat</div>
          <select
            value={statCol}
            onChange={(e) => setStatCol(e.target.value)}
            style={{
              padding: "6px 10px", borderRadius: "6px",
              border: "1px solid var(--border)",
              background: "var(--bg-tertiary)", color: "var(--text-primary)", fontSize: "12px",
            }}
          >
            {statOptions.map((s) => (
              <option key={s} value={s}>{s.replace(/_/g, " ")}</option>
            ))}
          </select>
        </div>
        <div>
          <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>
            Miscoverage α: {(alpha * 100).toFixed(0)}% (target {((1 - alpha) * 100).toFixed(0)}% coverage)
          </div>
          <input
            type="range" min={0.05} max={0.40} step={0.05} value={alpha}
            onChange={(e) => setAlpha(parseFloat(e.target.value))}
            style={{ width: "180px", accentColor: "var(--accent)" }}
          />
        </div>
      </div>

      {/* Conformal q_hat summary */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "10px", marginBottom: "16px" }}>
        {[
          {
            label: "Conformal q̂",
            value: conformalQ.data ? (isNaN(conformalQ.data.q_hat) ? "—" : `±${conformalQ.data.q_hat.toFixed(1)}`) : "…",
            color: "var(--text-primary)",
          },
          {
            label: "Empirical Coverage",
            value: conformalQ.data?.empirical_coverage != null
              ? `${(conformalQ.data.empirical_coverage * 100).toFixed(1)}%`
              : "—",
            color: conformalQ.data?.empirical_coverage != null
              ? coverageColor(conformalQ.data.empirical_coverage - (1 - alpha))
              : "var(--text-muted)",
          },
          {
            label: "Avg Interval Width",
            value: conformalQ.data?.avg_interval_width != null
              ? conformalQ.data.avg_interval_width.toFixed(1)
              : "—",
            color: "var(--text-muted)",
          },
        ].map(({ label, value, color }) => (
          <div key={label} className="card" style={{ textAlign: "center" }}>
            <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>{label}</div>
            <div className="font-bold text-xl" style={{ color }}>{value}</div>
          </div>
        ))}
      </div>

      {conformalQ.data?.note && (
        <div className="text-xs mb-4" style={{ color: "var(--text-muted)", fontStyle: "italic" }}>
          {conformalQ.data.note}
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "16px", marginBottom: "16px" }}>
        {/* Reliability diagram */}
        <div className="card">
          <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
            Reliability Diagram
          </div>
          {reliabilityPoints.length > 0 ? (
            <Plot
              data={[
                {
                  type: "scatter", mode: "lines", x: [0, 1], y: [1, 1],
                  line: { color: "#555", dash: "dash", width: 1 },
                  name: "Perfect", showlegend: true,
                },
                {
                  type: "scatter", mode: "lines+markers",
                  x: xs, y: ys,
                  marker: { color: "#4ECDC4", size: 7 },
                  line: { color: "#4ECDC4", width: 2 },
                  name: `${position} ${statCol.replace(/_/g, " ")}`,
                },
              ]}
              layout={{
                height: 260,
                paper_bgcolor: "transparent", plot_bgcolor: "transparent",
                font: { color: "#c9d1d9", size: 11 },
                xaxis: { title: "Predicted Quantile Bin", range: [0, 1], gridcolor: "#30363d" },
                yaxis: { title: "Observed / Expected Ratio", gridcolor: "#30363d" },
                margin: { t: 10, b: 50, l: 60, r: 10 },
                legend: { x: 0.5, y: 1, bgcolor: "transparent" },
              }}
              config={{ displayModeBar: false }}
              style={{ width: "100%" }}
            />
          ) : (
            <div className="text-xs" style={{ color: "var(--text-muted)", padding: "40px", textAlign: "center" }}>
              No walk-forward predictions available.
              Run model training to generate calibration data.
            </div>
          )}
        </div>

        {/* Multi-level coverage */}
        <div className="card">
          <div className="text-sm font-semibold mb-3" style={{ color: "var(--text-secondary)" }}>
            Interval Coverage by Level
          </div>
          {(coverage.data?.levels ?? []).length > 0 ? (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px" }}>
              <thead>
                <tr style={{ borderBottom: "1px solid var(--border)" }}>
                  {["Level", "Nominal", "Empirical", "Width", "Error"].map((h) => (
                    <th key={h} style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)", fontWeight: 500 }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(coverage.data?.levels ?? []).map((lv) => (
                  <tr key={lv.alpha} style={{ borderBottom: "1px solid var(--border)" }}>
                    <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-primary)" }}>
                      {((1 - lv.alpha) * 100).toFixed(0)}%
                    </td>
                    <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)" }}>
                      {(lv.nominal_coverage * 100).toFixed(0)}%
                    </td>
                    <td style={{ padding: "7px 10px", textAlign: "right", color: coverageColor(lv.coverage_error), fontWeight: 700 }}>
                      {(lv.empirical_coverage * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-secondary)" }}>
                      {lv.avg_width.toFixed(1)}
                    </td>
                    <td style={{ padding: "7px 10px", textAlign: "right", color: coverageColor(lv.coverage_error), fontWeight: 600 }}>
                      {lv.coverage_error > 0 ? "+" : ""}{(lv.coverage_error * 100).toFixed(1)}pp
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="text-xs" style={{ color: "var(--text-muted)", padding: "40px", textAlign: "center" }}>
              No coverage data. Run model training first.
            </div>
          )}
          {coverage.data && coverage.data.n_points > 0 && (
            <div className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>
              n = {coverage.data.n_points} calibration points
            </div>
          )}
        </div>
      </div>

      <div className="text-xs" style={{ color: "var(--text-muted)" }}>
        Split-conformal guarantees marginal coverage under exchangeability.
        Calibration requires walk-forward prediction data — green = well-calibrated (error &lt; 3pp),
        yellow = moderate miscalibration, red = needs recalibration.
      </div>
    </div>
  );
}
