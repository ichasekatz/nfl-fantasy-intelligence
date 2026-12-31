"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const POSITIONS = ["QB", "RB", "WR", "TE"];
const STAT_COLS: Record<string, string[]> = {
  QB: ["passing_yards", "passing_tds", "rushing_yards"],
  RB: ["rushing_yards", "rushing_tds", "receptions", "receiving_yards"],
  WR: ["receiving_yards", "receptions", "targets", "receiving_tds"],
  TE: ["receiving_yards", "receptions", "targets"],
};

interface LeaderboardRow {
  player_id: string;
  stat_col: string;
  n_games: number;
  mae_model: number;
  mae_baseline: number;
  skill_score: number;
  bias: number;
  rmse: number;
  crps: number | null;
  player_mean: number;
}

interface LeaderboardResponse {
  rows: LeaderboardRow[];
  position: string;
  stat_col: string | null;
  n_players: number;
}

function skillColor(s: number): string {
  if (s > 0.15) return "#4ECDC4";
  if (s > 0.05) return "#7BC8C0";
  if (s > -0.05) return "#FFD700";
  return "#FF6B35";
}

function skillBar(s: number): string {
  const pct = Math.min(Math.max(s * 100, -50), 100);
  const w = Math.abs(pct);
  const color = pct >= 0 ? "#4ECDC4" : "#FF6B35";
  return `linear-gradient(to right, ${pct >= 0 ? `transparent ${50}%, ${color} ${50}%` : `${color} ${50 - w}%, transparent ${50}%`})`;
}

export default function LeaderboardPage() {
  const [position, setPosition] = useState("WR");
  const [statCol, setStatCol] = useState("receiving_yards");
  const [minGames, setMinGames] = useState(5);
  const [sortKey, setSortKey] = useState<keyof LeaderboardRow>("skill_score");
  const [sortAsc, setSortAsc] = useState(false);

  const { data, isLoading } = useQuery<LeaderboardResponse>({
    queryKey: ["predictability/leaderboard", position, statCol, minGames],
    queryFn: () =>
      fetch(
        `${API_BASE}/predictability/leaderboard?position=${position}&stat_col=${statCol}&min_games=${minGames}&limit=100`
      ).then((r) => r.json()),
    staleTime: 10 * 60 * 1000,
  });

  const rows = [...(data?.rows ?? [])].sort((a, b) => {
    const av = a[sortKey] ?? 0;
    const bv = b[sortKey] ?? 0;
    return sortAsc ? (av as number) - (bv as number) : (bv as number) - (av as number);
  });

  const topSkill = rows[0]?.skill_score ?? 0;
  const avgSkill = rows.length ? rows.reduce((s, r) => s + r.skill_score, 0) / rows.length : 0;
  const pctPositive = rows.length ? rows.filter((r) => r.skill_score > 0).length / rows.length : 0;

  function toggleSort(key: keyof LeaderboardRow) {
    if (sortKey === key) setSortAsc((v) => !v);
    else { setSortKey(key); setSortAsc(false); }
  }

  function SortHeader({ k, label }: { k: keyof LeaderboardRow; label: string }) {
    const active = sortKey === k;
    return (
      <th
        onClick={() => toggleSort(k)}
        style={{
          padding: "7px 10px", textAlign: "right", cursor: "pointer",
          color: active ? "var(--accent)" : "var(--text-muted)",
          fontWeight: active ? 700 : 500, fontSize: "11px",
          userSelect: "none",
        }}
      >
        {label} {active ? (sortAsc ? "↑" : "↓") : ""}
      </th>
    );
  }

  return (
    <div style={{ padding: "24px", maxWidth: "1100px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Predictability Leaderboard
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Players ranked by skill score = 1 - MAE_model / MAE_baseline.
        Positive = model beats naive player-mean forecast. Computed on walk-forward predictions (no look-ahead).
      </p>

      {/* Controls */}
      <div className="card mb-5" style={{ padding: "14px", display: "flex", gap: "16px", flexWrap: "wrap", alignItems: "flex-end" }}>
        <div>
          <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Position</div>
          <div style={{ display: "flex", gap: "6px" }}>
            {POSITIONS.map((p) => (
              <button key={p} onClick={() => { setPosition(p); setStatCol(STAT_COLS[p][0]); }}
                style={{
                  padding: "5px 12px", borderRadius: "12px",
                  border: "1px solid var(--border)",
                  background: position === p ? "var(--accent)" : "var(--bg-tertiary)",
                  color: position === p ? "white" : "var(--text-muted)",
                  cursor: "pointer", fontSize: "12px",
                }}>{p}</button>
            ))}
          </div>
        </div>
        <div>
          <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Stat</div>
          <select value={statCol} onChange={(e) => setStatCol(e.target.value)}
            style={{ padding: "6px 10px", borderRadius: "6px", border: "1px solid var(--border)", background: "var(--bg-tertiary)", color: "var(--text-primary)", fontSize: "12px" }}>
            {(STAT_COLS[position] ?? []).map((s) => (
              <option key={s} value={s}>{s.replace(/_/g, " ")}</option>
            ))}
          </select>
        </div>
        <div>
          <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Min games: {minGames}</div>
          <input type="range" min={1} max={20} value={minGames} onChange={(e) => setMinGames(Number(e.target.value))}
            style={{ width: "120px", accentColor: "var(--accent)" }} />
        </div>
      </div>

      {/* Summary KPIs */}
      {rows.length > 0 && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "10px", marginBottom: "16px" }}>
          {[
            { label: "Top Skill Score", value: (topSkill * 100).toFixed(1) + "%", color: skillColor(topSkill) },
            { label: "Avg Skill Score", value: (avgSkill * 100).toFixed(1) + "%", color: skillColor(avgSkill) },
            { label: "Players > Baseline", value: (pctPositive * 100).toFixed(0) + "%", color: "var(--text-primary)" },
          ].map(({ label, value, color }) => (
            <div key={label} className="card" style={{ textAlign: "center" }}>
              <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>{label}</div>
              <div className="font-bold text-xl" style={{ color }}>{value}</div>
            </div>
          ))}
        </div>
      )}

      {/* Leaderboard table */}
      <div className="card">
        {isLoading ? (
          <div className="text-sm" style={{ color: "var(--text-muted)", padding: "40px", textAlign: "center" }}>Loading…</div>
        ) : rows.length === 0 ? (
          <div className="text-sm" style={{ color: "var(--text-muted)", padding: "40px", textAlign: "center" }}>
            No walk-forward predictions found for {position} / {statCol.replace(/_/g, " ")}.
            Run model training to generate prediction data.
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px" }}>
              <thead>
                <tr style={{ borderBottom: "1px solid var(--border)" }}>
                  <th style={{ padding: "7px 10px", textAlign: "left", color: "var(--text-muted)", fontWeight: 500, fontSize: "11px" }}>#</th>
                  <SortHeader k="player_id" label="Player" />
                  <SortHeader k="n_games" label="Games" />
                  <SortHeader k="player_mean" label="Avg Actual" />
                  <SortHeader k="mae_baseline" label="MAE Base" />
                  <SortHeader k="mae_model" label="MAE Model" />
                  <SortHeader k="skill_score" label="Skill %" />
                  <SortHeader k="bias" label="Bias" />
                  <SortHeader k="rmse" label="RMSE" />
                  {rows.some((r) => r.crps !== null) && <SortHeader k="crps" label="CRPS" />}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={`${r.player_id}-${r.stat_col}`} style={{ borderBottom: "1px solid var(--border)" }}>
                    <td style={{ padding: "6px 10px", color: "var(--text-muted)" }}>{i + 1}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-primary)", fontWeight: 600 }}>{r.player_id}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.n_games}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-secondary)" }}>{r.player_mean.toFixed(1)}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.mae_baseline.toFixed(1)}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-secondary)" }}>{r.mae_model.toFixed(1)}</td>
                    <td style={{ padding: "6px 10px", textAlign: "right", fontWeight: 700, color: skillColor(r.skill_score) }}>
                      {r.skill_score >= 0 ? "+" : ""}{(r.skill_score * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: "6px 10px", textAlign: "right", color: Math.abs(r.bias) < 2 ? "var(--text-muted)" : "#FFD700" }}>
                      {r.bias >= 0 ? "+" : ""}{r.bias.toFixed(1)}
                    </td>
                    <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.rmse.toFixed(1)}</td>
                    {rows.some((x) => x.crps !== null) && (
                      <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-muted)" }}>
                        {r.crps !== null ? r.crps.toFixed(2) : "—"}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="text-xs mt-3" style={{ color: "var(--text-muted)" }}>
        Skill score = 1 - MAE_model / MAE_baseline. Baseline = player historical mean per game.
        Walk-forward evaluation — no look-ahead bias. CRPS requires predicted std deviation.
      </div>
    </div>
  );
}
