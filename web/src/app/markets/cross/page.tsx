"use client";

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

type CrossRow = {
  player: string;
  stat: string;
  threshold: number | null;
  kalshi_ask: number | null;
  poly_ask: number | null;
  spread: number | null;
};

function normalize(s: string) {
  return s.toLowerCase().replace(/[^a-z0-9]/g, "");
}

function buildCrossRows(kalshi: ContractRow[], poly: ContractRow[]): CrossRow[] {
  const result: CrossRow[] = [];
  for (const k of kalshi) {
    const kPlayer = normalize(k.player_name_raw);
    const kStat = normalize(k.stat_col_raw);
    const match = poly.find(
      (p) =>
        normalize(p.player_name_raw) === kPlayer &&
        normalize(p.stat_col_raw) === kStat
    );
    const polyAsk = match?.yes_ask ?? null;
    const kalshiAsk = k.yes_ask ?? null;
    const spread = kalshiAsk != null && polyAsk != null ? polyAsk - kalshiAsk : null;
    result.push({
      player: k.player_name_raw,
      stat: k.stat_col_raw,
      threshold: k.threshold_raw,
      kalshi_ask: kalshiAsk,
      poly_ask: polyAsk,
      spread,
    });
  }
  return result.sort((a, b) => Math.abs(b.spread ?? 0) - Math.abs(a.spread ?? 0));
}

export default function CrossMarketPage() {
  const kalshiQ = useQuery<ContractRow[]>({
    queryKey: ["kalshi-contracts-cross"],
    queryFn: () => fetch(`${API_BASE}/markets/contracts?provider=kalshi`).then((r) => r.json()),
    retry: false,
  });
  const polyQ = useQuery<ContractRow[]>({
    queryKey: ["poly-contracts-cross"],
    queryFn: () => fetch(`${API_BASE}/markets/contracts?provider=polymarket`).then((r) => r.json()),
    retry: false,
  });

  const isLoading = kalshiQ.isLoading || polyQ.isLoading;
  const isError = kalshiQ.isError || polyQ.isError;
  const rows = isLoading || isError ? [] : buildCrossRows(kalshiQ.data ?? [], polyQ.data ?? []);
  const matched = rows.filter((r) => r.poly_ask != null);

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Cross-Market Comparison</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Kalshi vs Polymarket YES ask prices for matching player-stat contracts
        </div>
      </div>

      <div
        style={{
          background: "var(--bg-card)",
          border: "1px solid var(--accent-warn)",
          borderRadius: 8,
          padding: "10px 16px",
          fontSize: 12,
          color: "var(--accent-warn)",
          marginBottom: 20,
        }}
      >
        Research only. Price differences do not guarantee executable arbitrage. Settlement rules may differ.
      </div>

      {/* KPIs */}
      <div style={{ display: "flex", gap: 12, marginBottom: 24, flexWrap: "wrap" }}>
        {[
          ["Kalshi Contracts", kalshiQ.isLoading ? "…" : (kalshiQ.data?.length ?? 0)],
          ["Polymarket Contracts", polyQ.isLoading ? "…" : (polyQ.data?.length ?? 0)],
          ["Matched Pairs", isLoading ? "…" : matched.length],
        ].map(([label, val]) => (
          <div key={label as string} style={{ background: "var(--bg-card)", border: "1px solid var(--border)", borderRadius: 8, padding: "16px 20px", minWidth: 140 }}>
            <div style={{ color: "var(--text-muted)", fontSize: 11, marginBottom: 4 }}>{label}</div>
            <div style={{ color: "var(--accent)", fontSize: 22, fontWeight: 700 }}>{val}</div>
          </div>
        ))}
      </div>

      {isLoading && <div style={{ color: "var(--text-muted)" }}>Loading…</div>}
      {isError && <div style={{ color: "var(--accent-bad)" }}>Failed to load contracts.</div>}

      {!isLoading && !isError && (
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
            <thead>
              <tr style={{ color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
                {["Player", "Stat", "Threshold", "Kalshi Ask", "Poly Ask", "Spread"].map((h) => (
                  <th key={h} style={{ padding: "8px 10px", textAlign: "left", fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr><td colSpan={6} style={{ padding: 16, color: "var(--text-muted)", textAlign: "center" }}>No cross-market data.</td></tr>
              ) : rows.map((r, i) => {
                const spreadAbs = Math.abs(r.spread ?? 0);
                const spreadColor = spreadAbs > 0.05 ? "var(--accent)" : "var(--text-primary)";
                return (
                  <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                    <td style={{ padding: "7px 10px" }}>{r.player}</td>
                    <td style={{ padding: "7px 10px", color: "var(--text-muted)" }}>{r.stat}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.threshold ?? "—"}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.kalshi_ask?.toFixed(3) ?? "—"}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.poly_ask?.toFixed(3) ?? "—"}</td>
                    <td style={{ padding: "7px 10px", textAlign: "right", color: spreadColor, fontWeight: spreadAbs > 0.05 ? 700 : 400 }}>
                      {r.spread != null ? (r.spread >= 0 ? "+" : "") + r.spread.toFixed(3) : "—"}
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
