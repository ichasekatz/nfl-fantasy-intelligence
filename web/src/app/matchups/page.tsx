"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";
import PosBadge from "@/components/PosBadge";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Position = "QB" | "RB" | "WR" | "TE";
const POSITIONS: Position[] = ["QB", "RB", "WR", "TE"];

interface MatchupRow {
  player_id: string;
  player_name: string;
  position: string;
  team: string;
  opp: string;
  opp_rank_vs_pos: number | null;
  projected_pts: number;
  floor: number;
  ceiling: number;
  matchup_grade: "A" | "B" | "C" | "D" | "F";
}

interface MatchupResponse {
  week: number;
  season: number;
  position: string;
  matchups: MatchupRow[];
}

const GRADE_COLOR: Record<string, string> = {
  A: "#2ecc71",
  B: "#4ECDC4",
  C: "#FFD700",
  D: "#FF6B35",
  F: "#e74c3c",
};

export default function MatchupsPage() {
  const [position, setPosition] = useState<Position>("WR");
  const [season, setSeason] = useState(2026);
  const [week, setWeek] = useState(1);

  const { data, isLoading, isError } = useQuery<MatchupResponse>({
    queryKey: ["matchups", position, season, week],
    queryFn: () =>
      fetch(`${API_BASE}/matchups?position=${position}&season=${season}&week=${week}`).then((r) => {
        if (!r.ok) throw new Error("Not found");
        return r.json();
      }),
    retry: false,
  });

  const rows = data?.matchups ?? [];
  const sortedRows = [...rows].sort((a, b) => b.projected_pts - a.projected_pts);

  const gradeA = rows.filter((r) => r.matchup_grade === "A").length;
  const gradeF = rows.filter((r) => r.matchup_grade === "F").length;
  const avgProj = rows.length > 0 ? rows.reduce((s, r) => s + r.projected_pts, 0) / rows.length : 0;

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Matchup Explorer</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Defensive matchup grades per player. Requires matchup data pipeline.
        </div>
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap", alignItems: "center" }}>
        <div style={{ display: "flex", gap: 6 }}>
          {POSITIONS.map((p) => (
            <button key={p} className={`chip ${position === p ? "active" : ""}`} onClick={() => setPosition(p)}>
              {p}
            </button>
          ))}
        </div>
        <label style={{ fontSize: 13, color: "var(--text-muted)", display: "flex", gap: 6, alignItems: "center" }}>
          Season
          <select className="input-field" value={season} onChange={(e) => setSeason(Number(e.target.value))}>
            {[2026, 2025, 2024, 2023, 2022, 2021, 2020].map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
        <label style={{ fontSize: 13, color: "var(--text-muted)", display: "flex", gap: 6, alignItems: "center" }}>
          Week
          <input type="number" className="input-field" style={{ width: 60 }} min={1} max={18} value={week} onChange={(e) => setWeek(Number(e.target.value))} />
        </label>
      </div>

      {!isError && rows.length > 0 && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 20 }}>
          <div className="metric-card">
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Grade A matchups</div>
            <div style={{ fontSize: 20, fontWeight: 700, color: GRADE_COLOR.A }}>{gradeA}</div>
          </div>
          <div className="metric-card">
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Avg Projected</div>
            <div style={{ fontSize: 20, fontWeight: 700 }}>{avgProj.toFixed(1)}</div>
          </div>
          <div className="metric-card">
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Tough matchups (F)</div>
            <div style={{ fontSize: 20, fontWeight: 700, color: GRADE_COLOR.F }}>{gradeF}</div>
          </div>
        </div>
      )}

      {isError && (
        <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
          Matchup endpoint not available. Backend may need matchup data pipeline.
        </div>
      )}

      {!isError && rows.length === 0 && !isLoading && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          No matchup data for {position} in {season} Week {week}.
        </div>
      )}

      {sortedRows.length > 0 && (
        <>
          <div className="card" style={{ padding: 0, marginBottom: 20 }}>
            <Plot
              data={[
                {
                  x: sortedRows.slice(0, 20).map((r) => r.player_name),
                  y: sortedRows.slice(0, 20).map((r) => r.projected_pts),
                  error_y: {
                    type: "data",
                    array: sortedRows.slice(0, 20).map((r) => r.ceiling - r.projected_pts),
                    arrayminus: sortedRows.slice(0, 20).map((r) => r.projected_pts - r.floor),
                    visible: true,
                    color: "#4a5a7a",
                  },
                  type: "bar",
                  marker: {
                    color: sortedRows.slice(0, 20).map((r) => GRADE_COLOR[r.matchup_grade] ?? "#4ECDC4"),
                    opacity: 0.8,
                  },
                  name: "Projected",
                },
              ]}
              layout={{
                paper_bgcolor: "transparent",
                plot_bgcolor: "#1a1a2e",
                font: { color: "#e0e0e0", size: 11 },
                xaxis: { gridcolor: "#2a3a5e", tickangle: -45, tickfont: { size: 9 } },
                yaxis: { title: "Projected FP", gridcolor: "#2a3a5e" },
                margin: { t: 16, r: 16, b: 100, l: 60 },
                height: 320,
                showlegend: false,
              }}
              config={{ displayModeBar: false, responsive: true }}
              style={{ width: "100%" }}
            />
          </div>

          <div className="card" style={{ padding: 0 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Player</th>
                  <th>Pos</th>
                  <th>Team</th>
                  <th>Opp</th>
                  <th style={{ textAlign: "right" }}>Opp Rank</th>
                  <th style={{ textAlign: "right" }}>Floor</th>
                  <th style={{ textAlign: "right" }}>Proj</th>
                  <th style={{ textAlign: "right" }}>Ceiling</th>
                  <th>Grade</th>
                </tr>
              </thead>
              <tbody>
                {sortedRows.map((r, i) => (
                  <tr key={r.player_id}>
                    <td style={{ color: "var(--text-muted)", fontSize: 12 }}>{i + 1}</td>
                    <td>
                      <a href={`/players/${r.player_id}`} style={{ color: "var(--accent-teal)", textDecoration: "none" }}>
                        {r.player_name}
                      </a>
                    </td>
                    <td><PosBadge pos={r.position} /></td>
                    <td style={{ color: "var(--text-muted)" }}>{r.team}</td>
                    <td style={{ color: "var(--text-muted)" }}>vs {r.opp}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>
                      {r.opp_rank_vs_pos !== null ? `#${r.opp_rank_vs_pos}` : "—"}
                    </td>
                    <td style={{ textAlign: "right", fontSize: 12, color: "var(--text-muted)" }}>{r.floor.toFixed(1)}</td>
                    <td style={{ textAlign: "right", fontWeight: 700 }}>{r.projected_pts.toFixed(1)}</td>
                    <td style={{ textAlign: "right", fontSize: 12, color: "var(--text-muted)" }}>{r.ceiling.toFixed(1)}</td>
                    <td>
                      <span style={{
                        fontSize: 12, fontWeight: 700, padding: "2px 8px", borderRadius: 4,
                        background: (GRADE_COLOR[r.matchup_grade] ?? "#4ECDC4") + "22",
                        color: GRADE_COLOR[r.matchup_grade] ?? "#4ECDC4",
                      }}>
                        {r.matchup_grade}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
