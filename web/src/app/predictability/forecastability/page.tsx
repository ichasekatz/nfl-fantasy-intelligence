"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type ForecastabilityRank = {
  stat_col: string;
  n_obs: number;
  skill_score: number;
  skill_lower: number;
  skill_upper: number;
  mae: number;
  mae_baseline: number;
  rmse: number;
  bias: number;
  relative_mae: number;
  seasons: number[];
  note: string;
};

type SeasonTrend = {
  stat_col: string;
  season: number;
  n_obs: number;
  skill_score: number;
  mae: number;
  mae_baseline: number;
};

type ForecastabilityResponse = {
  rankings: ForecastabilityRank[];
  season_trends: SeasonTrend[];
  position: string;
  n_stats: number;
};

function skillColor(s: number) {
  if (s > 0.2) return "var(--accent-teal)";
  if (s > 0.05) return "var(--warn)";
  if (s > -0.05) return "var(--text-primary)";
  return "var(--bad)";
}

function ciBar(lower: number, upper: number, skill: number) {
  const lo = Math.max(-0.3, lower);
  const hi = Math.min(1.0, upper);
  const leftPct = ((lo + 0.3) / 1.3) * 100;
  const widthPct = ((hi - lo) / 1.3) * 100;
  const ptPct = ((skill + 0.3) / 1.3) * 100;
  return (
    <div style={{ position: "relative", height: 10, background: "var(--bg-tertiary)", borderRadius: 4, width: 120 }}>
      <div
        style={{
          position: "absolute",
          left: `${leftPct}%`,
          width: `${widthPct}%`,
          height: "100%",
          background: "var(--accent-teal)",
          opacity: 0.3,
          borderRadius: 4,
        }}
      />
      <div
        style={{
          position: "absolute",
          left: `${ptPct}%`,
          top: 0,
          width: 2,
          height: "100%",
          background: skillColor(skill),
          transform: "translateX(-50%)",
        }}
      />
    </div>
  );
}

export default function ForecastabilityPage() {
  const [position, setPosition] = useState("WR");
  const [minObs, setMinObs] = useState(30);
  const [viewStat, setViewStat] = useState<string | null>(null);

  const { data, isLoading, isError } = useQuery<ForecastabilityResponse>({
    queryKey: ["forecastability", position, minObs],
    queryFn: () =>
      fetch(`${API_BASE}/predictability/forecastability?position=${position}&min_obs=${minObs}`).then(
        (r) => r.json()
      ),
    retry: false,
  });

  const rankings = data?.rankings ?? [];
  const seasonTrends = data?.season_trends ?? [];
  const statTrend = viewStat
    ? seasonTrends
        .filter((r) => r.stat_col === viewStat)
        .sort((a, b) => a.season - b.season)
    : [];

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>
          Stat Forecastability Rankings
        </h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Skill score with 90% bootstrap CI. Dimensionless: comparable across stat types.
          Bayesian shrinkage applied for small samples.
        </div>
      </div>

      {/* Filters */}
      <div className="card" style={{ marginBottom: 20, display: "flex", gap: 16, flexWrap: "wrap", alignItems: "center" }}>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>POSITION</div>
          <div style={{ display: "flex", gap: 6 }}>
            {["WR", "RB", "QB", "TE"].map((p) => (
              <button
                key={p}
                className={`chip ${position === p ? "active" : ""}`}
                onClick={() => { setPosition(p); setViewStat(null); }}
              >
                {p}
              </button>
            ))}
          </div>
        </div>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>MIN OBS</div>
          <input
            type="number"
            className="input-field"
            style={{ width: 80 }}
            min={5}
            max={500}
            value={minObs}
            onChange={(e) => setMinObs(Number(e.target.value))}
          />
        </div>
      </div>

      {isLoading && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>Loading…</div>
      )}

      {isError && (
        <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
          No walk-forward predictions found for {position}. Run the training pipeline first.
        </div>
      )}

      {!isLoading && !isError && rankings.length === 0 && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          <div style={{ fontSize: 24, marginBottom: 12 }}>📊</div>
          <div>No stats meet min_obs={minObs}. Try a lower threshold.</div>
        </div>
      )}

      {rankings.length > 0 && (
        <div style={{ display: "grid", gridTemplateColumns: viewStat ? "1fr 1fr" : "1fr", gap: 20 }}>
          {/* Rankings table */}
          <div className="card" style={{ padding: 0 }}>
            <div style={{ padding: "10px 16px", borderBottom: "1px solid var(--border)", fontSize: 12, color: "var(--text-muted)" }}>
              {rankings.length} stats ranked by skill score (higher = more forecastable)
            </div>
            <div style={{ overflowX: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Stat</th>
                    <th style={{ textAlign: "right" }}>Skill ↑</th>
                    <th>90% CI</th>
                    <th style={{ textAlign: "right" }}>Rel MAE</th>
                    <th style={{ textAlign: "right" }}>Bias</th>
                    <th style={{ textAlign: "right" }}>N</th>
                    <th>Seasons</th>
                  </tr>
                </thead>
                <tbody>
                  {rankings.map((r, i) => (
                    <tr
                      key={r.stat_col}
                      onClick={() => setViewStat(viewStat === r.stat_col ? null : r.stat_col)}
                      style={{
                        cursor: "pointer",
                        background: viewStat === r.stat_col ? "var(--bg-hover)" : undefined,
                      }}
                    >
                      <td style={{ color: "var(--text-muted)", fontSize: 11 }}>{i + 1}</td>
                      <td style={{ fontWeight: 500 }}>{r.stat_col.replace(/_/g, " ")}</td>
                      <td
                        style={{
                          textAlign: "right",
                          fontWeight: 700,
                          color: skillColor(r.skill_score),
                        }}
                      >
                        {r.skill_score > 0 ? "+" : ""}{(r.skill_score * 100).toFixed(1)}%
                      </td>
                      <td>{ciBar(r.skill_lower, r.skill_upper, r.skill_score)}</td>
                      <td style={{ textAlign: "right", color: "var(--text-muted)", fontSize: 12 }}>
                        {(r.relative_mae * 100).toFixed(1)}%
                      </td>
                      <td
                        style={{
                          textAlign: "right",
                          fontSize: 12,
                          color: Math.abs(r.bias) > 3 ? "var(--warn)" : "var(--text-muted)",
                        }}
                      >
                        {r.bias > 0 ? "+" : ""}{r.bias.toFixed(1)}
                      </td>
                      <td style={{ textAlign: "right", fontSize: 11, color: "var(--text-muted)" }}>
                        {r.n_obs.toLocaleString()}
                      </td>
                      <td style={{ fontSize: 11, color: "var(--text-muted)" }}>
                        {r.seasons.length > 0 ? `${r.seasons[0]}–${r.seasons[r.seasons.length - 1]}` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Season trend for selected stat */}
          {viewStat && statTrend.length > 0 && (
            <div className="card" style={{ padding: "16px" }}>
              <div style={{ fontWeight: 600, marginBottom: 12, fontSize: 14 }}>
                {viewStat.replace(/_/g, " ")} — Season Trend
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Season</th>
                    <th style={{ textAlign: "right" }}>Skill</th>
                    <th style={{ textAlign: "right" }}>MAE</th>
                    <th style={{ textAlign: "right" }}>Baseline MAE</th>
                    <th style={{ textAlign: "right" }}>N</th>
                  </tr>
                </thead>
                <tbody>
                  {statTrend.map((r) => (
                    <tr key={r.season}>
                      <td>{r.season}</td>
                      <td
                        style={{
                          textAlign: "right",
                          fontWeight: 700,
                          color: skillColor(r.skill_score),
                        }}
                      >
                        {r.skill_score > 0 ? "+" : ""}
                        {(r.skill_score * 100).toFixed(1)}%
                      </td>
                      <td style={{ textAlign: "right" }}>{r.mae.toFixed(1)}</td>
                      <td style={{ textAlign: "right", color: "var(--text-muted)" }}>
                        {r.mae_baseline.toFixed(1)}
                      </td>
                      <td style={{ textAlign: "right", color: "var(--text-muted)", fontSize: 11 }}>
                        {r.n_obs}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div style={{ marginTop: 12, fontSize: 11, color: "var(--text-muted)" }}>
                Click a row in the rankings table to view its season trend.
              </div>
            </div>
          )}
        </div>
      )}

      <div className="card" style={{ marginTop: 20, fontSize: 12, color: "var(--text-secondary)" }}>
        <div style={{ fontWeight: 600, marginBottom: 6 }}>Methodology</div>
        <ul style={{ margin: 0, paddingLeft: 18, lineHeight: 1.8 }}>
          <li>Skill score = 1 − MAE_model / MAE_baseline (player mean baseline)</li>
          <li>Bootstrap CI: 500 resamples, 90% percentile method</li>
          <li>Bayesian shrinkage: small samples pooled toward skill=0</li>
          <li>Relative MAE: MAE / mean(actual) — dimensionless, cross-stat comparable</li>
          <li>All evaluations use walk-forward out-of-sample predictions (no look-ahead)</li>
        </ul>
      </div>
    </div>
  );
}
