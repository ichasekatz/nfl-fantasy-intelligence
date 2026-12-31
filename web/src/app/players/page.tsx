"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type Position } from "@/lib/api";
import PosBadge from "@/components/PosBadge";

export default function PlayersPage() {
  const [search, setSearch] = useState("");
  const [position, setPosition] = useState<Position | "">("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [timer, setTimer] = useState<ReturnType<typeof setTimeout> | null>(null);

  const handleSearch = (v: string) => {
    setSearch(v);
    if (timer) clearTimeout(timer);
    setTimer(setTimeout(() => setDebouncedSearch(v), 300));
  };

  const { data, isLoading, isError } = useQuery({
    queryKey: ["players/search", debouncedSearch, position],
    queryFn: () =>
      fetch(`${process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"}/players/search?q=${encodeURIComponent(debouncedSearch)}&position=${position}&limit=50`).then((r) => r.json()),
    retry: false,
    enabled: debouncedSearch.length >= 2 || position !== "",
  });

  const players: { player_id: string; player_name: string; position: string; team: string; seasons_in_data: number[] }[] = data?.players ?? [];

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Player Explorer</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>Search for any NFL player to view career stats and predictions.</div>
      </div>

      <div style={{ display: "flex", gap: 12, marginBottom: 20 }}>
        <input
          className="input-field"
          style={{ maxWidth: 320 }}
          placeholder="Search by name (min 2 characters)…"
          value={search}
          onChange={(e) => handleSearch(e.target.value)}
          autoFocus
        />
        <select className="select-field" value={position} onChange={(e) => setPosition(e.target.value as Position | "")}>
          <option value="">All Positions</option>
          {["QB", "RB", "WR", "TE"].map((p) => <option key={p} value={p}>{p}</option>)}
        </select>
      </div>

      {!data && !isLoading && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          Type at least 2 characters to search players.
        </div>
      )}
      {isLoading && <div style={{ color: "var(--text-muted)", padding: 24 }}>Searching…</div>}
      {isError && (
        <div style={{ color: "var(--warn)", padding: 24 }}>
          Backend offline. Start: <code>uv run uvicorn nfl_intelligence.api.app:app --reload</code>
        </div>
      )}

      {players.length > 0 && (
        <div className="card" style={{ padding: 0 }}>
          <div style={{ padding: "12px 16px", borderBottom: "1px solid var(--border)", fontSize: 12, color: "var(--text-muted)" }}>
            {players.length} results
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Player</th>
                <th>Pos</th>
                <th>Team</th>
                <th>Seasons in data</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {players.map((p) => (
                <tr key={p.player_id} style={{ cursor: "pointer" }} onClick={() => window.location.href = `/players/${p.player_id}`}>
                  <td style={{ fontWeight: 500 }}>{p.player_name}</td>
                  <td><PosBadge pos={p.position} /></td>
                  <td style={{ color: "var(--text-muted)" }}>{p.team}</td>
                  <td style={{ color: "var(--text-muted)", fontSize: 12 }}>{p.seasons_in_data.join(", ")}</td>
                  <td style={{ color: "var(--accent-teal)", fontSize: 12 }}>View →</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {data && players.length === 0 && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          No players found matching your search.
        </div>
      )}
    </div>
  );
}
