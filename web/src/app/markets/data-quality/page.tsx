"use client";

import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type ProviderStatus = {
  name: string;
  status: string;
  contract_count: number;
  last_updated: string | null;
  error: string | null;
};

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
  volume_usd: number | null;
};

function hoursAgo(ts: string | null): string {
  if (!ts) return "—";
  const diff = (Date.now() - new Date(ts).getTime()) / 3600000;
  if (diff < 1) return `${Math.round(diff * 60)}m ago`;
  return `${diff.toFixed(1)}h ago`;
}

function statusBadge(status: string) {
  const cfg: Record<string, { bg: string; color: string }> = {
    live: { bg: "var(--accent)", color: "#000" },
    error: { bg: "var(--accent-bad)", color: "#fff" },
    unavailable: { bg: "var(--bg-secondary)", color: "var(--text-muted)" },
  };
  const s = cfg[status.toLowerCase()] ?? cfg.unavailable;
  return (
    <span style={{ background: s.bg, color: s.color, borderRadius: 4, padding: "3px 10px", fontSize: 12, fontWeight: 700, letterSpacing: 1 }}>
      {status.toUpperCase()}
    </span>
  );
}

export default function MarketDataQualityPage() {
  const providersQ = useQuery<ProviderStatus[]>({
    queryKey: ["providers-dq"],
    queryFn: () => fetch(`${API_BASE}/markets/providers`).then((r) => r.json()),
    retry: false,
  });

  const contractsQ = useQuery<ContractRow[]>({
    queryKey: ["contracts-dq"],
    queryFn: () => fetch(`${API_BASE}/markets/contracts`).then((r) => r.json()),
    retry: false,
  });

  const providers = providersQ.data ?? [];
  const contracts = contractsQ.data ?? [];

  const byProvider: Record<string, ContractRow[]> = {};
  for (const c of contracts) {
    byProvider[c.provider] = byProvider[c.provider] ?? [];
    byProvider[c.provider].push(c);
  }

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 24 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Market Data Quality</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Provider health, contract coverage, and data freshness
        </div>
      </div>

      {/* Provider cards */}
      <h2 style={{ fontSize: 15, fontWeight: 600, marginBottom: 12, color: "var(--text-muted)" }}>Provider Status</h2>
      {providersQ.isLoading && <div style={{ color: "var(--text-muted)", marginBottom: 24 }}>Loading providers…</div>}
      {providersQ.isError && <div style={{ color: "var(--accent-bad)", marginBottom: 24 }}>Failed to load providers.</div>}
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginBottom: 32 }}>
        {providers.map((p) => {
          const pContracts = byProvider[p.name] ?? [];
          const withVol = pContracts.filter((c) => c.volume_usd != null).length;
          const pctVol = pContracts.length > 0 ? Math.round((withVol / pContracts.length) * 100) : 0;
          return (
            <div key={p.name} style={{ background: "var(--bg-card)", border: "1px solid var(--border)", borderRadius: 10, padding: "20px 24px", minWidth: 220 }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 12 }}>
                <div style={{ fontWeight: 700, fontSize: 15, textTransform: "capitalize" }}>{p.name}</div>
                {statusBadge(p.status)}
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px 16px", fontSize: 12 }}>
                <div style={{ color: "var(--text-muted)" }}>Contracts</div>
                <div style={{ fontWeight: 600 }}>{p.contract_count}</div>
                <div style={{ color: "var(--text-muted)" }}>Last Updated</div>
                <div>{hoursAgo(p.last_updated)}</div>
                <div style={{ color: "var(--text-muted)" }}>% With Volume</div>
                <div style={{ color: pctVol > 50 ? "var(--accent)" : "var(--accent-warn)" }}>{pctVol}%</div>
              </div>
              {p.error && (
                <div style={{ marginTop: 12, padding: "6px 10px", background: "rgba(231,76,60,0.1)", borderRadius: 6, fontSize: 11, color: "var(--accent-bad)", fontFamily: "monospace" }}>
                  {p.error}
                </div>
              )}
            </div>
          );
        })}
        {providers.length === 0 && !providersQ.isLoading && (
          <div style={{ color: "var(--text-muted)", fontSize: 13 }}>No provider data available.</div>
        )}
      </div>

      {/* Contracts table */}
      <h2 style={{ fontSize: 15, fontWeight: 600, marginBottom: 12, color: "var(--text-muted)" }}>All Contracts</h2>
      {contractsQ.isLoading && <div style={{ color: "var(--text-muted)" }}>Loading contracts…</div>}
      {contractsQ.isError && <div style={{ color: "var(--accent-bad)" }}>Failed to load contracts.</div>}
      {!contractsQ.isLoading && !contractsQ.isError && (
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
            <thead>
              <tr style={{ color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
                {["Provider", "Contract ID", "Title", "Status", "Volume (USD)"].map((h) => (
                  <th key={h} style={{ padding: "8px 10px", textAlign: "left", fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {contracts.length === 0 ? (
                <tr><td colSpan={5} style={{ padding: 16, color: "var(--text-muted)", textAlign: "center" }}>No contracts.</td></tr>
              ) : contracts.slice(0, 100).map((c, i) => (
                <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                  <td style={{ padding: "7px 10px", textTransform: "capitalize" }}>{c.provider}</td>
                  <td style={{ padding: "7px 10px", fontFamily: "monospace", fontSize: 11, color: "var(--text-muted)" }}>{c.contract_id.slice(0, 14)}…</td>
                  <td style={{ padding: "7px 10px", maxWidth: 240, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{c.title}</td>
                  <td style={{ padding: "7px 10px" }}>
                    <span style={{
                      background: c.status === "open" ? "var(--accent)" : "var(--bg-secondary)",
                      color: c.status === "open" ? "#000" : "var(--text-muted)",
                      borderRadius: 4, padding: "2px 6px", fontSize: 11, fontWeight: 600,
                    }}>{c.status}</span>
                  </td>
                  <td style={{ padding: "7px 10px", textAlign: "right", color: c.volume_usd != null ? "var(--text-primary)" : "var(--text-muted)" }}>
                    {c.volume_usd != null ? `$${c.volume_usd.toLocaleString()}` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {contracts.length > 100 && (
            <div style={{ padding: "10px 10px", color: "var(--text-muted)", fontSize: 12 }}>
              Showing first 100 of {contracts.length} contracts.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
