"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type ContractRow = {
  contract_id: string;
  provider: string;
  title: string;
  player_name_raw: string;
  stat_col_raw: string;
  threshold_raw: number | null;
  direction_raw: string;
  yes_bid: number | null;
  yes_ask: number | null;
  status: string;
};

function kpi(label: string, value: string | number) {
  return (
    <div
      style={{
        background: "var(--bg-card)",
        border: "1px solid var(--border)",
        borderRadius: 8,
        padding: "16px 20px",
        minWidth: 140,
      }}
    >
      <div style={{ color: "var(--text-muted)", fontSize: 11, marginBottom: 4 }}>{label}</div>
      <div style={{ color: "var(--accent)", fontSize: 22, fontWeight: 700 }}>{value}</div>
    </div>
  );
}

export default function PolymarketMonitorPage() {
  const [statusFilter, setStatusFilter] = useState("all");

  const { data, isLoading, isError } = useQuery<ContractRow[]>({
    queryKey: ["polymarket-contracts"],
    queryFn: () =>
      fetch(`${API_BASE}/markets/contracts?provider=polymarket`).then((r) => r.json()),
    retry: false,
  });

  const rows = (data ?? []).filter(
    (r) => statusFilter === "all" || r.status === statusFilter
  );

  const total = rows.length;
  const withAsk = rows.filter((r) => r.yes_ask != null);
  const avgAsk =
    withAsk.length > 0
      ? (withAsk.reduce((s, r) => s + (r.yes_ask ?? 0), 0) / withAsk.length).toFixed(3)
      : "—";
  const pctOpen =
    total > 0
      ? Math.round((rows.filter((r) => r.status === "open").length / total) * 100)
      : 0;

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Polymarket Monitor</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Live Polymarket prediction market contracts for NFL player props
        </div>
      </div>

      {/* Filters */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap" }}>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          style={{
            background: "var(--bg-card)",
            border: "1px solid var(--border)",
            color: "var(--text-primary)",
            borderRadius: 6,
            padding: "6px 10px",
            fontSize: 13,
          }}
        >
          <option value="all">All Statuses</option>
          <option value="open">Open</option>
          <option value="closed">Closed</option>
          <option value="settled">Settled</option>
        </select>
      </div>

      {/* KPIs */}
      <div style={{ display: "flex", gap: 12, marginBottom: 24, flexWrap: "wrap" }}>
        {kpi("Contracts", isLoading ? "…" : total)}
        {kpi("Avg YES Ask", isLoading ? "…" : avgAsk)}
        {kpi("% Open", isLoading ? "…" : `${pctOpen}%`)}
      </div>

      {isLoading && <div style={{ color: "var(--text-muted)" }}>Loading…</div>}
      {isError && <div style={{ color: "var(--accent-bad)" }}>Failed to load contracts.</div>}

      {!isLoading && !isError && (
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
            <thead>
              <tr style={{ color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
                {["Contract ID", "Title", "Player", "Stat", "Threshold", "Direction", "YES Bid", "YES Ask", "Status"].map((h) => (
                  <th key={h} style={{ padding: "8px 10px", textAlign: "left", fontWeight: 600, whiteSpace: "nowrap" }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr><td colSpan={9} style={{ padding: 16, color: "var(--text-muted)", textAlign: "center" }}>No contracts found.</td></tr>
              ) : rows.map((r, i) => (
                <tr key={r.contract_id + i} style={{ borderBottom: "1px solid var(--border)" }}>
                  <td style={{ padding: "7px 10px", fontFamily: "monospace", fontSize: 11, color: "var(--text-muted)" }}>{r.contract_id.slice(0, 12)}…</td>
                  <td style={{ padding: "7px 10px", maxWidth: 200, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{r.title}</td>
                  <td style={{ padding: "7px 10px" }}>{r.player_name_raw}</td>
                  <td style={{ padding: "7px 10px", color: "var(--text-muted)" }}>{r.stat_col_raw}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.threshold_raw ?? "—"}</td>
                  <td style={{ padding: "7px 10px" }}>{r.direction_raw}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.yes_bid != null ? r.yes_bid.toFixed(3) : "—"}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.yes_ask != null ? r.yes_ask.toFixed(3) : "—"}</td>
                  <td style={{ padding: "7px 10px" }}>
                    <span style={{
                      background: r.status === "open" ? "var(--accent)" : r.status === "settled" ? "var(--bg-secondary)" : "var(--accent-warn)",
                      color: r.status === "open" ? "#000" : "var(--text-muted)",
                      borderRadius: 4,
                      padding: "2px 6px",
                      fontSize: 11,
                      fontWeight: 600,
                    }}>{r.status}</span>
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
