"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export default function MarketsPage() {
  const [provider, setProvider] = useState<"all" | "kalshi" | "polymarket">("all");
  const [minEdge, setMinEdge] = useState(0.03);

  const { data, isLoading, isError } = useQuery({
    queryKey: ["markets", provider],
    queryFn: () =>
      fetch(`${API_BASE}/markets?provider=${provider}`).then((r) => {
        if (!r.ok) throw new Error("Not found");
        return r.json();
      }),
    retry: false,
  });

  const contracts: Record<string, unknown>[] = data?.contracts ?? [];
  const filtered = contracts.filter((c) => Number(c.edge ?? 0) >= minEdge);

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Market Monitor</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Research-only. Model probability vs market-implied probability. No automated trading.
        </div>
      </div>

      {/* API key status */}
      <div className="card" style={{ marginBottom: 20, padding: "12px 16px" }}>
        <div style={{ fontWeight: 600, marginBottom: 8, fontSize: 13 }}>Provider Status</div>
        <div style={{ display: "flex", gap: 20 }}>
          {["Kalshi", "Polymarket"].map((p) => (
            <div key={p} style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <span style={{ color: "var(--text-muted)" }}>●</span>
              <span>{p}</span>
              <span style={{ color: "var(--text-muted)", fontSize: 11 }}>Set {p.toUpperCase()}_API_KEY in .env</span>
            </div>
          ))}
        </div>
      </div>

      {/* Filters */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, alignItems: "center" }}>
        <div style={{ display: "flex", gap: 6 }}>
          {(["all", "kalshi", "polymarket"] as const).map((p) => (
            <button key={p} className={`chip ${provider === p ? "active" : ""}`} onClick={() => setProvider(p)}>
              {p}
            </button>
          ))}
        </div>
        <label style={{ fontSize: 13, color: "var(--text-secondary)", display: "flex", gap: 8, alignItems: "center" }}>
          Min edge:
          <input
            type="number"
            className="input-field"
            style={{ width: 70 }}
            step={0.01}
            min={0}
            value={minEdge}
            onChange={(e) => setMinEdge(Number(e.target.value))}
          />
        </label>
      </div>

      {isError && (
        <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
          Market endpoint not available. Ensure API keys are configured and backend is running.
        </div>
      )}

      {!isError && contracts.length === 0 && !isLoading && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          <div style={{ fontSize: 24, marginBottom: 12 }}>📡</div>
          <div style={{ fontWeight: 600, marginBottom: 8 }}>No market contracts loaded</div>
          <div style={{ fontSize: 13 }}>
            Configure KALSHI_API_KEY or POLYMARKET_API_KEY to fetch live contracts.
          </div>
        </div>
      )}

      {filtered.length > 0 && (
        <div className="card" style={{ padding: 0 }}>
          <div style={{ padding: "10px 16px", borderBottom: "1px solid var(--border)", fontSize: 12, color: "var(--text-muted)" }}>
            {filtered.length} contracts with edge ≥ {(minEdge * 100).toFixed(0)}%
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Player</th>
                <th>Stat</th>
                <th style={{ textAlign: "right" }}>Threshold</th>
                <th>Provider</th>
                <th style={{ textAlign: "right" }}>Model P</th>
                <th style={{ textAlign: "right" }}>Market P</th>
                <th style={{ textAlign: "right" }}>Edge</th>
                <th style={{ textAlign: "right" }}>Conf.</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((c, i) => {
                const edge = Number(c.edge ?? 0);
                return (
                  <tr key={i}>
                    <td style={{ fontWeight: 500 }}>{String(c.player_name ?? "?")}</td>
                    <td style={{ color: "var(--text-muted)", fontSize: 12 }}>{String(c.stat_col ?? "?")}</td>
                    <td style={{ textAlign: "right" }}>{String(c.threshold ?? "?")}</td>
                    <td style={{ color: "var(--text-muted)", fontSize: 11 }}>{String(c.provider ?? "?")}</td>
                    <td style={{ textAlign: "right", color: "var(--accent-teal)", fontWeight: 600 }}>
                      {typeof c.model_prob === "number" ? `${(c.model_prob * 100).toFixed(1)}%` : "—"}
                    </td>
                    <td style={{ textAlign: "right" }}>
                      {typeof c.market_prob === "number" ? `${(c.market_prob * 100).toFixed(1)}%` : "—"}
                    </td>
                    <td style={{ textAlign: "right", fontWeight: 700, color: edge > 0 ? "var(--good)" : "var(--bad)" }}>
                      {edge > 0 ? "+" : ""}{(edge * 100).toFixed(1)}%
                    </td>
                    <td style={{ textAlign: "right", fontSize: 11, color: "var(--text-muted)" }}>
                      {typeof c.confidence === "number" ? `${(c.confidence * 100).toFixed(0)}%` : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Methodology */}
      <div className="card" style={{ marginTop: 20, fontSize: 13, color: "var(--text-secondary)" }}>
        <div style={{ fontWeight: 600, marginBottom: 8 }}>Research Notes</div>
        <ul style={{ margin: 0, paddingLeft: 20, lineHeight: 1.8 }}>
          <li>Market-implied probability = ask price / (1 − fee rate)</li>
          <li>Edge = model probability − breakeven probability</li>
          <li>Conservative edge = edge − 1.96 × model uncertainty</li>
          <li>Confidence = geometric mean of name, stat, and threshold match scores</li>
          <li>No automated real-money trading is implemented or supported</li>
          <li>Statistical edge does not guarantee profit — execution risk, timing, and market resolution apply</li>
        </ul>
      </div>
    </div>
  );
}
