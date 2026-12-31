"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type Position } from "@/lib/api";
import PosBadge from "@/components/PosBadge";

const STAT_COLS = ["receiving_yards", "rushing_yards", "passing_yards", "receptions", "targets", "fantasy_points_hppr"];

export default function PredictabilityPage() {
  const [position, setPosition] = useState<Position | "">("");
  const [statCol, setStatCol] = useState("");
  const [sortBy, setSortBy] = useState("skill_score");

  const { data, isLoading, isError } = useQuery({
    queryKey: ["predictability", position, statCol, sortBy],
    queryFn: () =>
      api.predictability({ position: (position || undefined) as Position | undefined, stat_col: statCol || undefined }),
    retry: false,
  });

  const rows = (data ?? []) as Record<string, unknown>[];

  const getSortedRows = () => {
    if (!rows.length) return [];
    return [...rows].sort((a, b) => {
      const av = Number(a[sortBy] ?? 0);
      const bv = Number(b[sortBy] ?? 0);
      return sortBy === "mae" || sortBy === "rmse" || sortBy === "crps" || sortBy === "wis"
        ? av - bv
        : bv - av;
    });
  };

  const sorted = getSortedRows();

  const fmtNum = (v: unknown, dec = 3) =>
    typeof v === "number" ? v.toFixed(dec) : typeof v === "string" ? parseFloat(v).toFixed(dec) : "—";

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Predictability Lab</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Out-of-sample accuracy metrics per player × stat. Skill score &gt; 0 = model beats naive baseline.
        </div>
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap" }}>
        <select className="select-field" value={position} onChange={(e) => setPosition(e.target.value as Position | "")}>
          <option value="">All Positions</option>
          {["QB", "RB", "WR", "TE"].map((p) => <option key={p} value={p}>{p}</option>)}
        </select>

        <select className="select-field" value={statCol} onChange={(e) => setStatCol(e.target.value)}>
          <option value="">All Stats</option>
          {STAT_COLS.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>

        <select className="select-field" value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
          <option value="skill_score">Sort: Skill Score ↓</option>
          <option value="spearman_rho">Sort: Spearman ρ ↓</option>
          <option value="mae">Sort: MAE ↑</option>
          <option value="crps">Sort: CRPS ↑</option>
          <option value="n_games">Sort: Games ↓</option>
        </select>
      </div>

      {/* Metric legend */}
      <div className="card" style={{ marginBottom: 16, padding: "10px 16px" }}>
        <div style={{ display: "flex", gap: 24, flexWrap: "wrap", fontSize: 12, color: "var(--text-muted)" }}>
          <span><strong style={{ color: "var(--text-secondary)" }}>Skill</strong> = 1 − MAE/baseline_MAE (higher = better)</span>
          <span><strong style={{ color: "var(--text-secondary)" }}>CRPS</strong> = probabilistic calibration (lower = better)</span>
          <span><strong style={{ color: "var(--text-secondary)" }}>Brier</strong> = binary classification (lower = better)</span>
          <span><strong style={{ color: "var(--text-secondary)" }}>WIS</strong> = weighted interval score (lower = better)</span>
        </div>
      </div>

      {/* Table */}
      <div className="card" style={{ padding: 0 }}>
        {isLoading && <div style={{ padding: 24, color: "var(--text-muted)", textAlign: "center" }}>Loading…</div>}
        {isError && (
          <div style={{ padding: 24, color: "var(--warn)", textAlign: "center" }}>
            No predictability data. Run <code>scripts/run_predictability_lab.py</code> first.
          </div>
        )}
        {data && (
          <table className="data-table">
            <thead>
              <tr>
                <th>Player</th>
                <th>Pos</th>
                <th>Stat</th>
                <th style={{ textAlign: "right" }}>N Games</th>
                <th style={{ textAlign: "right" }}>Skill ↓</th>
                <th style={{ textAlign: "right" }}>ρ</th>
                <th style={{ textAlign: "right" }}>MAE</th>
                <th style={{ textAlign: "right" }}>CRPS</th>
                <th style={{ textAlign: "right" }}>Brier</th>
                <th style={{ textAlign: "right" }}>WIS</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((r, i) => {
                const skill = Number(r.skill_score ?? 0);
                const skillColor = skill > 0.1 ? "var(--good)" : skill > 0 ? "var(--accent-teal)" : "var(--bad)";
                return (
                  <tr key={`${r.gsis_id}-${r.stat_col}-${i}`}>
                    <td style={{ fontWeight: 500 }}>{String(r.player_name)}</td>
                    <td><PosBadge pos={String(r.position)} /></td>
                    <td style={{ color: "var(--text-muted)", fontSize: 12 }}>{String(r.stat_col)}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{String(r.n_games)}</td>
                    <td style={{ textAlign: "right", fontWeight: 700, color: skillColor }}>{fmtNum(r.skill_score)}</td>
                    <td style={{ textAlign: "right" }}>{fmtNum(r.spearman_rho)}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{fmtNum(r.mae, 1)}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{fmtNum(r.crps, 1)}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{fmtNum(r.brier_score)}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{fmtNum(r.wis, 1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
