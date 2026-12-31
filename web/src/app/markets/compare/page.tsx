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
  if (b < 0.15) return "var(--accent-teal)";
  if (b < 0.22) return "var(--warn)";
  return "var(--bad)";
}

const STAT_OPTIONS: Record<string, string[]> = {
  WR: ["receiving_yards", "receptions", "targets", "receiving_touchdowns"],
  RB: ["rushing_yards", "receiving_yards", "rushing_touchdowns"],
  QB: ["passing_yards", "passing_touchdowns", "interceptions", "rushing_yards"],
  TE: ["receiving_yards", "receptions", "targets"],
};

export default function MarketComparePage() {
  const [position, setPosition] = useState("WR");
  const [statCol, setStatCol] = useState("receiving_yards");
  const [threshold, setThreshold] = useState(74.5);
  const [minEvents, setMinEvents] = useState(10);

  const { data, isLoading, isError } = useQuery<AccuracyResponse>({
    queryKey: ["market-accuracy", position, statCol, threshold, minEvents],
    queryFn: () =>
      fetch(
        `${API_BASE}/markets/accuracy?position=${position}&stat_col=${statCol}&threshold=${threshold}&min_events=${minEvents}`
      ).then((r) => r.json()),
    retry: false,
  });

  const rows = data?.rows ?? [];
  const agg = data?.aggregate;

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>
          Model vs Market Accuracy
        </h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Brier score comparison: model P(stat &gt; threshold) vs market-implied probability.
          Research only — statistical accuracy ≠ profitability.
        </div>
      </div>

      {/* Filters */}
      <div className="card" style={{ marginBottom: 20, display: "flex", gap: 16, flexWrap: "wrap", alignItems: "center" }}>
        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>POSITION</div>
          <div style={{ display: "flex", gap: 6 }}>
            {["WR", "RB", "QB", "TE"].map((p) => (
              <button
                key={p}
                className={`chip ${position === p ? "active" : ""}`}
                onClick={() => {
                  setPosition(p);
                  setStatCol((STAT_OPTIONS[p] ?? [])[0] ?? "receiving_yards");
                }}
              >
                {p}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>STAT</div>
          <select
            className="input-field"
            value={statCol}
            onChange={(e) => setStatCol(e.target.value)}
            style={{ fontSize: 13 }}
          >
            {(STAT_OPTIONS[position] ?? []).map((s) => (
              <option key={s} value={s}>
                {s.replace(/_/g, " ")}
              </option>
            ))}
          </select>
        </div>

        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>THRESHOLD</div>
          <input
            type="number"
            className="input-field"
            style={{ width: 90 }}
            step={0.5}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
          />
        </div>

        <div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>MIN GAMES</div>
          <input
            type="number"
            className="input-field"
            style={{ width: 70 }}
            min={1}
            max={100}
            value={minEvents}
            onChange={(e) => setMinEvents(Number(e.target.value))}
          />
        </div>
      </div>

      {/* Aggregate KPIs */}
      {agg && agg.n_rows > 0 && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
            gap: 12,
            marginBottom: 20,
          }}
        >
          {[
            { label: "Avg Brier (Model)", value: agg.avg_model_brier.toFixed(4) },
            { label: "Median Brier", value: agg.median_model_brier.toFixed(4) },
            { label: "Best Brier", value: agg.best_model_brier.toFixed(4), good: true },
            { label: "Players", value: String(agg.n_rows) },
            ...(agg.avg_market_brier != null
              ? [
                  { label: "Avg Brier (Market)", value: agg.avg_market_brier.toFixed(4) },
                  {
                    label: "Model Win Rate",
                    value: `${((agg.model_win_rate ?? 0) * 100).toFixed(0)}%`,
                    good: (agg.model_win_rate ?? 0) >= 0.5,
                  },
                ]
              : []),
          ].map((kpi, i) => (
            <div key={i} className="card" style={{ padding: "14px 16px" }}>
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>{kpi.label}</div>
              <div
                style={{
                  fontSize: 20,
                  fontWeight: 700,
                  color:
                    kpi.good != null
                      ? kpi.good
                        ? "var(--accent-teal)"
                        : "var(--text-primary)"
                      : "var(--text-primary)",
                }}
              >
                {kpi.value}
              </div>
            </div>
          ))}
        </div>
      )}

      {isError && (
        <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
          No walk-forward predictions found for {position} / {statCol}. Run model training first.
        </div>
      )}
      {isLoading && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          Loading…
        </div>
      )}
      {!isLoading && !isError && rows.length === 0 && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          <div style={{ fontSize: 24, marginBottom: 12 }}>📊</div>
          <div>No accuracy rows. Try a lower Min Games threshold or a different stat.</div>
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
            {rows.length} players — P(stat &gt; {threshold}) · {statCol.replace(/_/g, " ")}
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Player</th>
                  <th style={{ textAlign: "right" }}>Games</th>
                  <th style={{ textAlign: "right" }}>Model Brier ↑</th>
                  <th style={{ textAlign: "right" }}>Log-Loss</th>
                  <th style={{ textAlign: "right" }}>Avg P(over)</th>
                  <th style={{ textAlign: "right" }}>Market Brier</th>
                  <th style={{ textAlign: "right" }}>Δ Brier</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={i}>
                    <td style={{ fontWeight: 500 }}>{r.player_id}</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>{r.n_events}</td>
                    <td
                      style={{
                        textAlign: "right",
                        fontWeight: 700,
                        color: brierColor(r.model_brier),
                      }}
                    >
                      {r.model_brier.toFixed(4)}
                    </td>
                    <td style={{ textAlign: "right", color: "var(--text-secondary)" }}>
                      {r.model_log_loss.toFixed(4)}
                    </td>
                    <td style={{ textAlign: "right" }}>{(r.model_avg_prob * 100).toFixed(1)}%</td>
                    <td style={{ textAlign: "right", color: "var(--text-muted)" }}>
                      {r.market_brier != null ? r.market_brier.toFixed(4) : "—"}
                    </td>
                    <td
                      style={{
                        textAlign: "right",
                        fontWeight: 600,
                        color:
                          r.brier_diff == null
                            ? "var(--text-muted)"
                            : r.brier_diff > 0
                            ? "var(--good)"
                            : "var(--bad)",
                      }}
                    >
                      {r.brier_diff != null
                        ? (r.brier_diff > 0 ? "+" : "") + r.brier_diff.toFixed(4)
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="card" style={{ marginTop: 20, fontSize: 12, color: "var(--text-secondary)" }}>
        {data?.disclaimer ?? "Research only. No real-money trading."}
      </div>
    </div>
  );
}
