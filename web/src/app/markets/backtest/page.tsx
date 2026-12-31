"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type AccuracyRow = {
  player_id: string;
  stat_col: string;
  threshold: number;
  n_events: number;
  model_brier: number;
  model_log_loss: number;
  model_avg_prob: number;
  market_brier: number | null;
  market_log_loss: number | null;
  market_avg_price: number | null;
  model_better: boolean | null;
  brier_diff: number | null;
  note: string;
};

type AccuracyAgg = {
  n_rows: number;
  avg_model_brier: number;
  median_model_brier: number;
  best_model_brier: number;
  worst_model_brier: number;
  n_with_market: number | null;
  avg_market_brier: number | null;
  model_win_rate: number | null;
  avg_brier_diff: number | null;
  note: string | null;
};

type AccuracyResponse = {
  rows: AccuracyRow[];
  aggregate: AccuracyAgg;
  disclaimer: string;
};

function brierColor(b: number) {
  if (b < 0.15) return "var(--accent)";
  if (b < 0.22) return "var(--accent-warn)";
  return "var(--accent-bad)";
}

function KpiCard({ label, value, sub }: { label: string; value: string | number; sub?: string }) {
  return (
    <div style={{ background: "var(--bg-card)", border: "1px solid var(--border)", borderRadius: 8, padding: "16px 20px", minWidth: 160 }}>
      <div style={{ color: "var(--text-muted)", fontSize: 11, marginBottom: 4 }}>{label}</div>
      <div style={{ color: "var(--accent)", fontSize: 22, fontWeight: 700 }}>{value}</div>
      {sub && <div style={{ color: "var(--text-muted)", fontSize: 11, marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

export default function MarketBacktestPage() {
  const [statFilter, setStatFilter] = useState("");
  const [minEvents, setMinEvents] = useState(5);
  const [position, setPosition] = useState("WR");

  const { data, isLoading, isError } = useQuery<AccuracyResponse>({
    queryKey: ["backtest-accuracy", position, statFilter, minEvents],
    queryFn: () =>
      fetch(
        `${API_BASE}/markets/accuracy?position=${position}${statFilter ? `&stat_col=${statFilter}` : ""}&min_events=${minEvents}`
      ).then((r) => r.json()),
    retry: false,
  });

  const rows = data?.rows ?? [];
  const agg = data?.aggregate;

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Historical Market Backtest</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Model Brier score vs market implied probability accuracy
        </div>
      </div>

      {/* Disclaimer */}
      <div style={{ background: "var(--bg-card)", border: "1px solid var(--accent-warn)", borderRadius: 8, padding: "10px 16px", fontSize: 12, color: "var(--accent-warn)", marginBottom: 20 }}>
        Brier score comparison is research-only. Statistical accuracy does not guarantee profitable execution.
      </div>

      {/* Filters */}
      <div style={{ display: "flex", gap: 12, marginBottom: 20, flexWrap: "wrap", alignItems: "center" }}>
        {["WR", "RB", "QB", "TE"].map((p) => (
          <button key={p} onClick={() => setPosition(p)} style={{
            padding: "5px 12px", borderRadius: 6, fontSize: 13, cursor: "pointer",
            background: position === p ? "var(--accent)" : "var(--bg-card)",
            color: position === p ? "#000" : "var(--text-primary)",
            border: "1px solid var(--border)",
          }}>{p}</button>
        ))}
        <input
          placeholder="stat_col filter"
          value={statFilter}
          onChange={(e) => setStatFilter(e.target.value)}
          style={{ background: "var(--bg-card)", border: "1px solid var(--border)", color: "var(--text-primary)", borderRadius: 6, padding: "6px 10px", fontSize: 13 }}
        />
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 13 }}>
          <span style={{ color: "var(--text-muted)" }}>Min events:</span>
          <input
            type="number"
            value={minEvents}
            onChange={(e) => setMinEvents(Number(e.target.value))}
            style={{ width: 60, background: "var(--bg-card)", border: "1px solid var(--border)", color: "var(--text-primary)", borderRadius: 6, padding: "5px 8px", fontSize: 13 }}
          />
        </div>
      </div>

      {/* KPIs */}
      <div style={{ display: "flex", gap: 12, marginBottom: 24, flexWrap: "wrap" }}>
        <KpiCard label="Model Win Rate" value={agg?.model_win_rate != null ? `${(agg.model_win_rate * 100).toFixed(0)}%` : "—"} sub="vs market" />
        <KpiCard label="Avg Model Brier" value={agg?.avg_model_brier?.toFixed(4) ?? "—"} />
        <KpiCard label="Avg Market Brier" value={agg?.avg_market_brier?.toFixed(4) ?? "—"} />
        <KpiCard label="Rows Evaluated" value={agg?.n_rows ?? (isLoading ? "…" : 0)} />
      </div>

      {isLoading && <div style={{ color: "var(--text-muted)" }}>Loading…</div>}
      {isError && <div style={{ color: "var(--accent-bad)" }}>Failed to load backtest data.</div>}

      {!isLoading && !isError && (
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
            <thead>
              <tr style={{ color: "var(--text-muted)", borderBottom: "2px solid var(--border)" }}>
                {["Player", "Stat", "Threshold", "Events", "Model Brier", "Market Brier", "Winner", "Δ Brier"].map((h) => (
                  <th key={h} style={{ padding: "8px 10px", textAlign: "left", fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr><td colSpan={8} style={{ padding: 16, color: "var(--text-muted)", textAlign: "center" }}>No data. Run model training to generate predictions.</td></tr>
              ) : rows.map((r, i) => (
                <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                  <td style={{ padding: "7px 10px" }}>{r.player_id}</td>
                  <td style={{ padding: "7px 10px", color: "var(--text-muted)" }}>{r.stat_col}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.threshold}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right" }}>{r.n_events}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right", color: brierColor(r.model_brier), fontWeight: 600 }}>{r.model_brier.toFixed(4)}</td>
                  <td style={{ padding: "7px 10px", textAlign: "right", color: r.market_brier != null ? brierColor(r.market_brier) : "var(--text-muted)" }}>
                    {r.market_brier?.toFixed(4) ?? "—"}
                  </td>
                  <td style={{ padding: "7px 10px" }}>
                    {r.model_better == null ? "—" : r.model_better
                      ? <span style={{ color: "var(--accent)", fontWeight: 600 }}>Model</span>
                      : <span style={{ color: "var(--accent-bad)", fontWeight: 600 }}>Market</span>}
                  </td>
                  <td style={{ padding: "7px 10px", textAlign: "right", color: (r.brier_diff ?? 0) < 0 ? "var(--accent)" : "var(--accent-bad)" }}>
                    {r.brier_diff != null ? (r.brier_diff >= 0 ? "+" : "") + r.brier_diff.toFixed(4) : "—"}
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
