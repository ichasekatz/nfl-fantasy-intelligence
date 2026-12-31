"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type SnapshotRow = {
  player_id: string;
  stat_col: string;
  season: number;
  week: number;
  snapshot_at: string;
  predicted_mean: number;
  predicted_std: number | null;
  threshold: number | null;
  prob_over: number | null;
  actual: number | null;
};

export default function PredictionHistoryPage() {
  const [playerId, setPlayerId] = useState("");
  const [statCol, setStatCol] = useState("receiving_yards");
  const [season, setSeason] = useState<number | "">(2024);
  const [limit, setLimit] = useState(100);

  const params = new URLSearchParams({ stat_col: statCol, limit: String(limit) });
  if (playerId) params.set("player_id", playerId);
  if (season !== "") params.set("season", String(season));

  const { data, isLoading, isError } = useQuery<SnapshotRow[]>({
    queryKey: ["snapshots", playerId, statCol, season, limit],
    queryFn: () =>
      fetch(`${API_BASE}/markets/snapshots?${params}`).then((r) => r.json()),
    retry: false,
  });

  const rows = Array.isArray(data) ? data : [];

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Prediction History</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Model forecast snapshots over time — track how predictions evolve week to week.
        </div>
      </div>

      {/* Filters */}
      <div className="card" style={{ marginBottom: 20, display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-end" }}>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>PLAYER ID</div>
          <input
            className="input-field"
            style={{ width: 140 }}
            placeholder="e.g. 00-003432"
            value={playerId}
            onChange={(e) => setPlayerId(e.target.value)}
          />
        </div>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>STAT</div>
          <select
            className="input-field"
            value={statCol}
            onChange={(e) => setStatCol(e.target.value)}
            style={{ fontSize: 13 }}
          >
            {[
              "receiving_yards", "receptions", "targets",
              "rushing_yards", "passing_yards", "passing_touchdowns",
            ].map((s) => (
              <option key={s} value={s}>{s.replace(/_/g, " ")}</option>
            ))}
          </select>
        </div>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>SEASON</div>
          <input
            type="number"
            className="input-field"
            style={{ width: 90 }}
            value={season}
            onChange={(e) => setSeason(e.target.value === "" ? "" : Number(e.target.value))}
            placeholder="All"
          />
        </div>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>LIMIT</div>
          <select
            className="input-field"
            value={limit}
            onChange={(e) => setLimit(Number(e.target.value))}
            style={{ fontSize: 13 }}
          >
            {[50, 100, 250, 500].map((n) => (
              <option key={n} value={n}>{n}</option>
            ))}
          </select>
        </div>
      </div>

      {isLoading && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          Loading…
        </div>
      )}

      {isError && (
        <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
          Could not load snapshots. Run at least one prediction pipeline to populate history.
        </div>
      )}

      {!isLoading && !isError && rows.length === 0 && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          <div style={{ fontSize: 24, marginBottom: 12 }}>📈</div>
          <div>No snapshots stored yet.</div>
          <div style={{ fontSize: 12, marginTop: 8 }}>
            Snapshots are saved automatically when the prediction pipeline runs.
          </div>
        </div>
      )}

      {rows.length > 0 && (
        <div className="card" style={{ padding: 0 }}>
          <div
            style={{
              padding: "10px 16px",
              borderBottom: "1px solid var(--border)",
              fontSize: 12,
              color: "var(--text-muted)",
            }}
          >
            {rows.length} snapshots
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Player</th>
                  <th>Stat</th>
                  <th style={{ textAlign: "right" }}>Season</th>
                  <th style={{ textAlign: "right" }}>Wk</th>
                  <th style={{ textAlign: "right" }}>Pred Mean</th>
                  <th style={{ textAlign: "right" }}>Pred Std</th>
                  <th style={{ textAlign: "right" }}>Threshold</th>
                  <th style={{ textAlign: "right" }}>P(over)</th>
                  <th style={{ textAlign: "right" }}>Actual</th>
                  <th>Snapshot At</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => {
                  const hit =
                    r.actual != null && r.threshold != null
                      ? r.actual > r.threshold
                      : null;
                  return (
                    <tr key={i}>
                      <td style={{ fontWeight: 500, fontSize: 12 }}>{r.player_id}</td>
                      <td style={{ color: "var(--text-muted)", fontSize: 11 }}>
                        {r.stat_col.replace(/_/g, " ")}
                      </td>
                      <td style={{ textAlign: "right" }}>{r.season}</td>
                      <td style={{ textAlign: "right" }}>{r.week}</td>
                      <td style={{ textAlign: "right", fontWeight: 600 }}>
                        {r.predicted_mean.toFixed(1)}
                      </td>
                      <td style={{ textAlign: "right", color: "var(--text-muted)" }}>
                        {r.predicted_std != null ? r.predicted_std.toFixed(1) : "—"}
                      </td>
                      <td style={{ textAlign: "right" }}>
                        {r.threshold != null ? r.threshold : "—"}
                      </td>
                      <td
                        style={{
                          textAlign: "right",
                          color:
                            r.prob_over != null
                              ? r.prob_over >= 0.6
                                ? "var(--accent-teal)"
                                : r.prob_over <= 0.4
                                ? "var(--warn)"
                                : "var(--text-primary)"
                              : "var(--text-muted)",
                          fontWeight: r.prob_over != null ? 600 : 400,
                        }}
                      >
                        {r.prob_over != null ? `${(r.prob_over * 100).toFixed(1)}%` : "—"}
                      </td>
                      <td
                        style={{
                          textAlign: "right",
                          color:
                            hit == null
                              ? "var(--text-muted)"
                              : hit
                              ? "var(--good)"
                              : "var(--bad)",
                          fontWeight: hit != null ? 700 : 400,
                        }}
                      >
                        {r.actual != null ? r.actual.toFixed(1) : "—"}
                      </td>
                      <td style={{ fontSize: 11, color: "var(--text-muted)" }}>
                        {r.snapshot_at.replace("T", " ").slice(0, 16)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
