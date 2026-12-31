"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type Position, type ScoringFormat, type PlayerProjection } from "@/lib/api";
import PosBadge from "@/components/PosBadge";
import { useCurrentSeason } from "@/lib/useCurrentSeason";

const POSITIONS: Position[] = ["QB", "RB", "WR", "TE"];
const FORMATS: { value: ScoringFormat; label: string }[] = [
  { value: "half_ppr", label: "Half-PPR" },
  { value: "standard", label: "Standard" },
  { value: "full_ppr", label: "Full-PPR" },
];

export default function ProjectionsPage() {
  const currentSeason = useCurrentSeason();
  const [position, setPosition] = useState<Position | "ALL">("ALL");
  const [format, setFormat] = useState<ScoringFormat>("half_ppr");
  const [season, setSeason] = useState<number | null>(null);
  const [week, setWeek] = useState<number | null>(null);
  const activeSeason = season ?? currentSeason.season;
  const activeWeek = week ?? currentSeason.week;
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");

  const { data, isLoading, isError } = useQuery({
    queryKey: ["projections", position, format, activeSeason, activeWeek, page],
    queryFn: () =>
      api.projections({
        position: position === "ALL" ? undefined : position,
        season: activeSeason,
        week: activeWeek,
        format,
        page,
        page_size: 50,
      }),
    retry: false,
  });

  const players = (data?.players ?? []).filter((p) =>
    p.player_name.toLowerCase().includes(search.toLowerCase())
  );

  const posColor: Record<string, string> = {
    QB: "var(--pos-qb)",
    RB: "var(--pos-rb)",
    WR: "var(--pos-wr)",
    TE: "var(--pos-te)",
  };

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Weekly Projections</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          EWM-based projections. Run the full pipeline for ML ensemble predictions.
        </div>
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap", alignItems: "center" }}>
        {/* Position filter */}
        <div style={{ display: "flex", gap: 6 }}>
          {(["ALL", ...POSITIONS] as const).map((pos) => (
            <button
              key={pos}
              className={`chip ${position === pos ? "active" : ""}`}
              onClick={() => { setPosition(pos); setPage(1); }}
            >
              {pos}
            </button>
          ))}
        </div>

        {/* Season/week */}
        <select
          className="select-field"
          value={activeSeason}
          onChange={(e) => { setSeason(Number(e.target.value)); setPage(1); }}
        >
          {[2026, 2025, 2024, 2023, 2022, 2021, 2020].map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>

        <select
          className="select-field"
          value={activeWeek}
          onChange={(e) => { setWeek(Number(e.target.value)); setPage(1); }}
        >
          {Array.from({ length: 18 }, (_, i) => i + 1).map((w) => (
            <option key={w} value={w}>Week {w}</option>
          ))}
        </select>

        {/* Format */}
        <select className="select-field" value={format} onChange={(e) => setFormat(e.target.value as ScoringFormat)}>
          {FORMATS.map((f) => (
            <option key={f.value} value={f.value}>{f.label}</option>
          ))}
        </select>

        {/* Search */}
        <input
          className="input-field"
          style={{ width: 200 }}
          placeholder="Search player..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>

      {/* Table */}
      <div className="card" style={{ padding: 0 }}>
        {isLoading && (
          <div style={{ padding: 24, color: "var(--text-muted)", textAlign: "center" }}>Loading projections…</div>
        )}
        {isError && (
          <div style={{ padding: 24, color: "var(--warn)", textAlign: "center" }}>
            Backend offline. Start: <code>uv run uvicorn nfl_intelligence.api.app:app --reload</code>
          </div>
        )}
        {data && (
          <>
            <div style={{ padding: "12px 16px", borderBottom: "1px solid var(--border)", fontSize: 12, color: "var(--text-muted)" }}>
              {data.total} players · Season {data.season} Week {data.week} · {format}
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Player</th>
                  <th>Pos</th>
                  <th>Team</th>
                  <th style={{ textAlign: "right" }}>Proj Pts</th>
                  <th style={{ textAlign: "right" }}>Floor</th>
                  <th style={{ textAlign: "right" }}>Ceiling</th>
                  <th style={{ textAlign: "right" }}>Std</th>
                </tr>
              </thead>
              <tbody>
                {players.map((p, i) => (
                  <tr key={p.player_id} style={{ cursor: "pointer" }}
                      onClick={() => window.location.href = `/players/${p.player_id}`}>
                    <td style={{ color: "var(--text-muted)" }}>{(page - 1) * 50 + i + 1}</td>
                    <td style={{ fontWeight: 500 }}>{p.player_name}</td>
                    <td><PosBadge pos={p.position} /></td>
                    <td style={{ color: "var(--text-muted)" }}>{p.team}</td>
                    <td style={{ textAlign: "right", color: "var(--accent-teal)", fontWeight: 700 }}>
                      {p.projected_points.toFixed(1)}
                    </td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{p.floor.toFixed(1)}</td>
                    <td style={{ textAlign: "right", color: "var(--text-secondary)" }}>{p.ceiling.toFixed(1)}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>±{p.std.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            {/* Pagination */}
            <div style={{ padding: "12px 16px", display: "flex", gap: 8, alignItems: "center", justifyContent: "flex-end", borderTop: "1px solid var(--border)" }}>
              <button className="btn-ghost" disabled={page === 1} onClick={() => setPage(p => p - 1)}>
                ← Prev
              </button>
              <span style={{ fontSize: 13, color: "var(--text-muted)" }}>Page {page}</span>
              <button className="btn-ghost" disabled={players.length < 50} onClick={() => setPage(p => p + 1)}>
                Next →
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
