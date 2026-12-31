"use client";

import { useState, useMemo } from "react";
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

type MovementRow = {
  player_id: string;
  stat_col: string;
  n_snapshots: number;
  min_prob: number;
  max_prob: number;
  prob_range: number;
  latest_prob: number | null;
  probs: number[];
};

function Sparkline({ probs }: { probs: number[] }) {
  if (probs.length < 2) return <span style={{ color: "var(--text-muted)", fontSize: 11 }}>—</span>;
  const W = 80, H = 24, PAD = 2;
  const minY = Math.min(...probs);
  const maxY = Math.max(...probs);
  const range = maxY - minY || 0.01;
  const pts = probs.map((p, i) => {
    const x = PAD + (i / (probs.length - 1)) * (W - PAD * 2);
    const y = H - PAD - ((p - minY) / range) * (H - PAD * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return (
    <svg width={W} height={H} style={{ display: "block" }}>
      <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth={1.5} strokeLinejoin="round" />
    </svg>
  );
}

export default function MarketMovementPage() {
  const [statFilter, setStatFilter] = useState("");

  const { data, isLoading, isError } = useQuery<SnapshotRow[]>({
    queryKey: ["snapshots-movement"],
    queryFn: () => fetch(`${API_BASE}/markets/snapshots?limit=500`).then((r) => r.json()),
    retry: false,
  });

  const rows = useMemo<MovementRow[]>(() => {
    const snaps = data ?? [];
    const groups: Record<string, SnapshotRow[]> = {};
    for (const s of snaps) {
      const key = `${s.player_id}|||${s.stat_col}`;
      groups[key] = groups[key] ?? [];
      groups[key].push(s);
    }
    return Object.entries(groups)
      .map(([key, snaps]) => {
        const [player_id, stat_col] = key.split("|||");
        const sorted = [...snaps].sort((a, b) => a.snapshot_at.localeCompare(b.snapshot_at));
        const probs = sorted.map((s) => s.prob_over).filter((p): p is number => p != null);
        if (probs.length === 0) return null;
        const min_prob = Math.min(...probs);
        const max_prob = Math.max(...probs);
        return {
          player_id,
          stat_col,
          n_snapshots: snaps.length,
          min_prob,
          max_prob,
          prob_range: max_prob - min_prob,
          latest_prob: probs[probs.length - 1] ?? null,
          probs,
        };
      })
      .filter((r): r is MovementRow => r != null)
      .sort((a, b) => b.prob_range - a.prob_range);
  }, [data]);

  const filtered = statFilter
    ? rows.filter((r) => r.stat_col.includes(statFilter))
    : rows;

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Market Movement Analysis</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          How model probability estimates shifted across prediction snapshots — most volatile first
        </div>
      </div>

      {/* Filters */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20 }}>
        <input
          placeholder="Filter by stat_col"
          value={statFilter}
          onChange={(e) => setStatFilter(e.target.value)}
          style={{ background: "var(--bg-card)", border: "1px solid var(--border)", color: "var(--text-primary)", borderRadius: 6, padding: "6px 10px", fontSize: 13, minWidth: 200 }}
        />
      </div>

      {/* KPIs */}
      <div style={{ display: "flex", gap: 12, marginBottom: 24, flexWrap: "wrap" }}>
        {[
          ["Player-Stat Pairs", isLoading ? "…" : filtered.length],
          ["Total Snapshots", isLoading ? "…" : (data?.length ?? 0)],
          ["Avg Prob Range", isLoading ? "…" : filtered.length > 0 ? (filtered.reduce((s, r) => s + r.prob_range, 0) / filtered.length).toFixed(3) : "—"],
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
                {["Player", "Stat", "Snapshots", "Min P", "Max P", "Range", "Latest P", "Trend"].map((h) => (
                  <th key={h} style={{ padding: "8px 10px", textAlign: "left", fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 ? (
                <tr><td colSpan={8} style={{ padding: 16, color: "var(--text-muted)", textAlign: "center" }}>No snapshot data.</td></tr>
              ) : filtered.map((r, i) => (
                <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                  <td style={{ padding: "7px 10px" }}>{r.player_id}</td>
                  <td style={{ padding: "7px 10px", color: "var(--text-muted)" }}>{r.stat_col}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.n_snapshots}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>{(r.min_prob * 100).toFixed(0)}%</td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>{(r.max_prob * 100).toFixed(0)}%</td>
                  <td style={{ padding: "7px 10px", textAlign: "right", fontWeight: 600, color: r.prob_range > 0.15 ? "var(--accent-warn)" : "var(--text-primary)" }}>
                    {(r.prob_range * 100).toFixed(0)}pp
                  </td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>
                    {r.latest_prob != null ? (r.latest_prob * 100).toFixed(0) + "%" : "—"}
                  </td>
                  <td style={{ padding: "7px 10px" }}>
                    <Sparkline probs={r.probs} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
