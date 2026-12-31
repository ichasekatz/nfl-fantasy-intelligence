"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import MetricCard from "@/components/MetricCard";

const CURRENT_SEASON = 2024;
const CURRENT_WEEK = 18;

export default function HomePage() {
  const health = useQuery({ queryKey: ["health"], queryFn: api.health });

  const wrRankings = useQuery({
    queryKey: ["rankings", "WR", CURRENT_SEASON, CURRENT_WEEK],
    queryFn: () => api.rankings("WR", CURRENT_SEASON, CURRENT_WEEK),
    retry: false,
  });

  const rbRankings = useQuery({
    queryKey: ["rankings", "RB", CURRENT_SEASON, CURRENT_WEEK],
    queryFn: () => api.rankings("RB", CURRENT_SEASON, CURRENT_WEEK),
    retry: false,
  });

  const apiOnline = health.data?.status === "ok";
  const apiStatus = health.isLoading ? "Connecting..." : apiOnline ? "Online" : "Offline";

  return (
    <div style={{ padding: "24px 32px", maxWidth: 1400 }}>
      {/* Header */}
      <div style={{ marginBottom: 24 }}>
        <h1 style={{ fontSize: 24, fontWeight: 700, color: "var(--text-primary)", margin: 0 }}>
          NFL Fantasy Intelligence
        </h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13, marginTop: 4, display: "flex", gap: 16 }}>
          <span>2024 Season · Week {CURRENT_WEEK}</span>
          <span style={{ color: apiOnline ? "var(--good)" : "var(--bad)" }}>
            ● API {apiStatus}
          </span>
        </div>
      </div>

      {/* API offline banner */}
      {!health.isLoading && !apiOnline && (
        <div
          style={{
            background: "rgba(243,156,18,0.1)",
            border: "1px solid var(--warn)",
            borderRadius: 8,
            padding: "12px 16px",
            marginBottom: 24,
            color: "var(--warn)",
            fontSize: 13,
          }}
        >
          <strong>Backend offline.</strong> Start API:{" "}
          <code style={{ background: "rgba(0,0,0,0.3)", padding: "2px 6px", borderRadius: 4, fontSize: 12 }}>
            uv run uvicorn nfl_intelligence.api.app:app --reload
          </code>
        </div>
      )}

      {/* Top metrics */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginBottom: 28 }}>
        <MetricCard label="Current Season" value="2024" sub="Week 18 — Playoffs" />
        <MetricCard label="Models Active" value="4" sub="EWM · LGBM · XGB · CatBoost" />
        <MetricCard label="Stat Models" value="13" sub="QB / RB / WR / TE" />
        <MetricCard label="Backtested" value="8+ Seasons" sub="Walk-forward validated" />
      </div>

      {/* Rankings preview */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, marginBottom: 28 }}>
        {/* WR Top 10 */}
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
            <div style={{ fontWeight: 600, fontSize: 14 }}>Top WRs — Week {CURRENT_WEEK}</div>
            <span style={{ fontSize: 11, color: "var(--text-muted)" }}>EWM model</span>
          </div>
          {wrRankings.isLoading && <div style={{ color: "var(--text-muted)", fontSize: 13 }}>Loading…</div>}
          {wrRankings.isError && (
            <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
              Run the backend to load live rankings.
            </div>
          )}
          {wrRankings.data && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Player</th>
                  <th>Team</th>
                  <th style={{ textAlign: "right" }}>Proj Pts</th>
                </tr>
              </thead>
              <tbody>
                {wrRankings.data.rankings.slice(0, 10).map((p) => (
                  <tr key={p.player_id}>
                    <td style={{ color: "var(--text-muted)" }}>{p.rank}</td>
                    <td>{p.player_name}</td>
                    <td style={{ color: "var(--text-muted)" }}>{p.team}</td>
                    <td style={{ textAlign: "right", color: "var(--accent-teal)", fontWeight: 600 }}>
                      {p.projected_points.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        {/* RB Top 10 */}
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
            <div style={{ fontWeight: 600, fontSize: 14 }}>Top RBs — Week {CURRENT_WEEK}</div>
            <span style={{ fontSize: 11, color: "var(--text-muted)" }}>EWM model</span>
          </div>
          {rbRankings.isLoading && <div style={{ color: "var(--text-muted)", fontSize: 13 }}>Loading…</div>}
          {rbRankings.isError && (
            <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
              Run the backend to load live rankings.
            </div>
          )}
          {rbRankings.data && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Player</th>
                  <th>Team</th>
                  <th style={{ textAlign: "right" }}>Proj Pts</th>
                </tr>
              </thead>
              <tbody>
                {rbRankings.data.rankings.slice(0, 10).map((p) => (
                  <tr key={p.player_id}>
                    <td style={{ color: "var(--text-muted)" }}>{p.rank}</td>
                    <td>{p.player_name}</td>
                    <td style={{ color: "var(--text-muted)" }}>{p.team}</td>
                    <td style={{ textAlign: "right", color: "var(--accent-teal)", fontWeight: 600 }}>
                      {p.projected_points.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Quick links */}
      <div className="card" style={{ marginBottom: 24 }}>
        <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 12 }}>Quick Access</div>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          {[
            { href: "/projections", label: "📊 Weekly Projections" },
            { href: "/players", label: "🏈 Player Explorer" },
            { href: "/distributions", label: "📈 Stat Distributions" },
            { href: "/predictability", label: "🎯 Predictability Lab" },
            { href: "/simulator", label: "🎰 Game Simulator" },
            { href: "/markets", label: "📡 Market Monitor" },
            { href: "/model-performance", label: "🔬 Model Performance" },
            { href: "/historical", label: "🗄️ Historical Data" },
          ].map((link) => (
            <a key={link.href} href={link.href} className="chip active">
              {link.label}
            </a>
          ))}
        </div>
      </div>

      {/* System info grid */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
        <div className="card">
          <div style={{ fontSize: 12, color: "var(--text-muted)", marginBottom: 8, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em" }}>
            Models
          </div>
          {[
            "EWM Baseline (3-game half-life)",
            "LightGBM w/ early stopping",
            "XGBoost (gradient boosted)",
            "CatBoost (ordered boosting)",
            "Weighted Avg Ensemble (NNLS)",
          ].map((m) => (
            <div key={m} style={{ fontSize: 12, color: "var(--text-secondary)", padding: "4px 0", borderBottom: "1px solid var(--border)" }}>
              ✓ {m}
            </div>
          ))}
        </div>
        <div className="card">
          <div style={{ fontSize: 12, color: "var(--text-muted)", marginBottom: 8, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em" }}>
            Stats Modeled
          </div>
          {[
            "Passing yards / TDs",
            "Rushing yards / TDs",
            "Receiving yards / TDs",
            "Receptions / Targets",
            "Target share / Snap %",
            "Fantasy points (H-PPR)",
          ].map((s) => (
            <div key={s} style={{ fontSize: 12, color: "var(--text-secondary)", padding: "4px 0", borderBottom: "1px solid var(--border)" }}>
              ✓ {s}
            </div>
          ))}
        </div>
        <div className="card">
          <div style={{ fontSize: 12, color: "var(--text-muted)", marginBottom: 8, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em" }}>
            Research Features
          </div>
          {[
            "Gaussian copula simulation",
            "Conformal prediction intervals",
            "Market discrepancy analysis",
            "Walk-forward backtesting",
            "CRPS / Brier / WIS metrics",
            "Era-specific model configs",
          ].map((f) => (
            <div key={f} style={{ fontSize: 12, color: "var(--text-secondary)", padding: "4px 0", borderBottom: "1px solid var(--border)" }}>
              ✓ {f}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
