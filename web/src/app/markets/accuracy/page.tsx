"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type SnapshotRow = {
  player_id: string;
  stat_col: string;
  season: number | null;
  week: number | null;
  snapshot_at: string;
  predicted_mean: number;
  predicted_std: number | null;
  threshold: number | null;
  prob_over: number | null;
  actual: number | null;
};

function hitStatus(row: SnapshotRow) {
  if (row.actual == null || row.threshold == null) return null;
  return row.actual >= row.threshold;
}

function probColor(p: number | null) {
  if (p == null) return "var(--text-muted)";
  if (p >= 0.6) return "var(--accent)";
  if (p <= 0.4) return "var(--accent-warn)";
  return "var(--text-primary)";
}

export default function AccuracyLabPage() {
  const [statFilter, setStatFilter] = useState("");
  const [seasonFilter, setSeasonFilter] = useState("");

  const { data, isLoading, isError } = useQuery<SnapshotRow[]>({
    queryKey: ["snapshots-accuracy", statFilter, seasonFilter],
    queryFn: () => {
      const params = new URLSearchParams({ limit: "200" });
      if (statFilter) params.set("stat_col", statFilter);
      if (seasonFilter) params.set("season", seasonFilter);
      return fetch(`${API_BASE}/markets/snapshots?${params}`).then((r) => r.json());
    },
    retry: false,
  });

  const rows = data ?? [];
  const withActual = rows.filter((r) => r.actual != null && r.threshold != null);
  const hits = withActual.filter((r) => hitStatus(r) === true).length;
  const pctHit = withActual.length > 0 ? Math.round((hits / withActual.length) * 100) : null;
  const withProb = rows.filter((r) => r.prob_over != null);
  const avgProb = withProb.length > 0
    ? (withProb.reduce((s, r) => s + (r.prob_over ?? 0), 0) / withProb.length).toFixed(3)
    : "—";

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Prediction Accuracy Lab</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Snapshot-level prediction accuracy against actual outcomes
        </div>
      </div>

      {/* Filters */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap" }}>
        <input
          placeholder="stat_col (e.g. receiving_yards)"
          value={statFilter}
          onChange={(e) => setStatFilter(e.target.value)}
          style={{ background: "var(--bg-card)", border: "1px solid var(--border)", color: "var(--text-primary)", borderRadius: 6, padding: "6px 10px", fontSize: 13, minWidth: 220 }}
        />
        <input
          placeholder="season (e.g. 2023)"
          value={seasonFilter}
          onChange={(e) => setSeasonFilter(e.target.value)}
          style={{ background: "var(--bg-card)", border: "1px solid var(--border)", color: "var(--text-primary)", borderRadius: 6, padding: "6px 10px", fontSize: 13, width: 120 }}
        />
      </div>

      {/* KPIs */}
      <div style={{ display: "flex", gap: 12, marginBottom: 24, flexWrap: "wrap" }}>
        {[
          ["Total Snapshots", isLoading ? "…" : rows.length],
          ["Hit Rate", isLoading ? "…" : (pctHit != null ? `${pctHit}%` : "—")],
          ["Avg P(Over)", isLoading ? "…" : avgProb],
          ["With Outcome", isLoading ? "…" : withActual.length],
        ].map(([label, val]) => (
          <div key={label as string} style={{ background: "var(--bg-card)", border: "1px solid var(--border)", borderRadius: 8, padding: "16px 20px", minWidth: 140 }}>
            <div style={{ color: "var(--text-muted)", fontSize: 11, marginBottom: 4 }}>{label}</div>
            <div style={{ color: "var(--accent)", fontSize: 22, fontWeight: 700 }}>{val}</div>
          </div>
        ))}
      </div>

      {isLoading && <div style={{ color: "var(--text-muted)" }}>Loading…</div>}
      {isError && <div style={{ color: "var(--accent-bad)" }}>Failed to load snapshots.</div>}

      {!isLoading && !isError && (
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
            <thead>
              <tr style={{ color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
                {["Player", "Stat", "Season", "Week", "Pred Mean", "Threshold", "P(Over)", "Actual", "Result"].map((h) => (
                  <th key={h} style={{ padding: "8px 10px", textAlign: "left", fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr><td colSpan={9} style={{ padding: 16, color: "var(--text-muted)", textAlign: "center" }}>No snapshots found.</td></tr>
              ) : rows.map((r, i) => {
                const hit = hitStatus(r);
                return (
                  <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                    <td style={{ padding: "7px 10px" }}>{r.player_id}</td>
                    <td style={{ padding: "7px 10px", color: "var(--text-muted)" }}>{r.stat_col}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.season ?? "—"}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.week ?? "—"}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.predicted_mean.toFixed(1)}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.threshold ?? "—"}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right", color: probColor(r.prob_over), fontWeight: 600 }}>
                      {r.prob_over != null ? (r.prob_over * 100).toFixed(0) + "%" : "—"}
                    </td>
                    <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.actual?.toFixed(1) ?? "—"}</td>
                    <td style={{ padding: "7px 10px" }}>
                      {hit == null
                        ? <span style={{ color: "var(--text-muted)" }}>—</span>
                        : hit
                          ? <span style={{ color: "var(--accent)", fontWeight: 600 }}>Hit</span>
                          : <span style={{ color: "var(--accent-bad)", fontWeight: 600 }}>Miss</span>}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
