"use client";

import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface DiscrepancyRow {
  contract_id: string;
  provider: string;
  player_name: string;
  stat_col: string;
  threshold: number | null;
  direction: string;
  model_prob: number | null;
  market_implied_prob: number | null;
  raw_gap: number | null;
  fee_adjusted_gap: number | null;
  model_std: number | null;
  confidence: string;
  warning: string;
}

interface ProviderStatus {
  provider: string;
  configured: boolean;
  description: string;
  terms_url: string;
  training_allowed: boolean;
}

function gapColor(gap: number | null): string {
  if (gap === null) return "var(--text-muted)";
  if (gap > 0.08) return "#4ECDC4";
  if (gap > 0.03) return "#A8E063";
  if (gap < -0.08) return "#FF6B35";
  if (gap < -0.03) return "#FFD700";
  return "var(--text-muted)";
}

export default function ModelVsMarketPage() {
  const { data: providers } = useQuery<ProviderStatus[]>({
    queryKey: ["markets/providers"],
    queryFn: () => fetch(`${API_BASE}/markets/providers`).then((r) => r.json()),
  });

  const { data: rows, isLoading } = useQuery<DiscrepancyRow[]>({
    queryKey: ["markets/discrepancy"],
    queryFn: () => fetch(`${API_BASE}/markets/discrepancy?min_gap=0.0`).then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
  });

  const rowList = rows ?? [];
  const configured = providers?.some((p) => p.configured);

  return (
    <div style={{ padding: "24px", maxWidth: "1100px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Model vs Market
      </h1>
      <p className="text-sm mb-2" style={{ color: "var(--text-muted)" }}>
        Comparison of model probability estimates against market-implied probabilities.
        A gap does not imply a profitable opportunity — fees, liquidity, and model uncertainty must be considered.
      </p>

      {/* Provider status */}
      <div style={{ display: "flex", gap: "10px", marginBottom: "20px", flexWrap: "wrap" }}>
        {(providers ?? []).map((p) => (
          <div
            key={p.provider}
            className="card"
            style={{ padding: "10px 16px", display: "flex", alignItems: "center", gap: "8px" }}
          >
            <div
              style={{
                width: "8px",
                height: "8px",
                borderRadius: "50%",
                background: p.configured ? "#4ECDC4" : "#FF6B35",
              }}
            />
            <div>
              <div className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
                {p.provider.charAt(0).toUpperCase() + p.provider.slice(1)}
              </div>
              <div className="text-xs" style={{ color: "var(--text-muted)" }}>
                {p.configured ? "API key configured" : "No API key — set env var"}
              </div>
            </div>
          </div>
        ))}
      </div>

      {!configured && (
        <div
          className="card mb-6"
          style={{ padding: "20px", borderLeft: "3px solid #FFD700" }}
        >
          <div className="font-semibold mb-1" style={{ color: "#FFD700" }}>Market data not configured</div>
          <div className="text-sm" style={{ color: "var(--text-muted)" }}>
            Set <code style={{ color: "var(--text-primary)" }}>KALSHI_API_KEY</code> or{" "}
            <code style={{ color: "var(--text-primary)" }}>POLYMARKET_API_KEY</code> environment
            variables to enable live market data. API keys are optional — the research platform
            works without them.
          </div>
          <div className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>
            Market data is for research only. Do not use for real-money trading. Verify provider
            terms of service before using any API.
          </div>
        </div>
      )}

      {isLoading && <div style={{ color: "var(--text-muted)" }}>Loading market comparisons…</div>}

      {rowList.length > 0 && (
        <>
          {/* Scatter: model vs market */}
          <div className="card mb-6">
            <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
              Model Probability vs Market-Implied Probability
            </div>
            <Plot
              data={[
                {
                  type: "scatter",
                  mode: "markers",
                  x: rowList.map((r) => r.market_implied_prob),
                  y: rowList.map((r) => r.model_prob),
                  marker: {
                    color: rowList.map((r) => r.raw_gap ?? 0),
                    colorscale: [
                      [0, "#FF6B35"],
                      [0.5, "#888"],
                      [1, "#4ECDC4"],
                    ],
                    size: 8,
                    showscale: true,
                    colorbar: { title: "Gap", thickness: 12 },
                  },
                  text: rowList.map((r) => `${r.player_name}: ${r.stat_col}`),
                  hovertemplate: "%{text}<br>Model: %{y:.3f}<br>Market: %{x:.3f}<extra></extra>",
                },
                {
                  type: "scatter",
                  mode: "lines",
                  x: [0, 1],
                  y: [0, 1],
                  line: { color: "#555", dash: "dash", width: 1 },
                  showlegend: false,
                },
              ]}
              layout={{
                height: 320,
                paper_bgcolor: "transparent",
                plot_bgcolor: "transparent",
                font: { color: "#c9d1d9", size: 11 },
                xaxis: { title: "Market-Implied Prob", range: [0, 1], gridcolor: "#30363d" },
                yaxis: { title: "Model Prob", range: [0, 1], gridcolor: "#30363d" },
                margin: { t: 10, b: 50, l: 55, r: 70 },
              }}
              config={{ displayModeBar: false }}
              style={{ width: "100%" }}
            />
          </div>

          {/* Table */}
          <div className="card">
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px" }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid var(--border)" }}>
                    {["Player", "Stat", "Threshold", "Model P", "Market P", "Raw Gap", "Fee-Adj Gap", "Confidence", "Provider"].map((h) => (
                      <th key={h} style={{ padding: "8px 10px", textAlign: "right", color: "var(--text-muted)", fontWeight: 500 }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rowList
                    .sort((a, b) => Math.abs(b.raw_gap ?? 0) - Math.abs(a.raw_gap ?? 0))
                    .map((r, i) => (
                      <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                        <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-primary)" }}>{r.player_name}</td>
                        <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.stat_col}</td>
                        <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.threshold ?? "—"}</td>
                        <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-secondary)" }}>
                          {r.model_prob !== null ? `${(r.model_prob * 100).toFixed(1)}%` : "—"}
                        </td>
                        <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-secondary)" }}>
                          {r.market_implied_prob !== null ? `${(r.market_implied_prob * 100).toFixed(1)}%` : "—"}
                        </td>
                        <td style={{ padding: "7px 10px", textAlign: "right", fontWeight: 700, color: gapColor(r.raw_gap) }}>
                          {r.raw_gap !== null ? `${(r.raw_gap * 100).toFixed(1)}pp` : "—"}
                        </td>
                        <td style={{ padding: "7px 10px", textAlign: "right", color: gapColor(r.fee_adjusted_gap) }}>
                          {r.fee_adjusted_gap !== null ? `${(r.fee_adjusted_gap * 100).toFixed(1)}pp` : "—"}
                        </td>
                        <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.confidence}</td>
                        <td style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)" }}>{r.provider}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {!isLoading && rowList.length === 0 && (
        <div className="card" style={{ textAlign: "center", padding: "40px", color: "var(--text-muted)" }}>
          No market comparison data available. Configure API keys and run the market matching pipeline.
        </div>
      )}

      <div className="text-xs mt-4" style={{ color: "var(--text-muted)" }}>
        Market-implied probabilities use ask prices (cost for a buyer). A positive gap means model is more
        optimistic than the market. This is research data only — not trading advice.
        Always verify settlement rules, fees, and model calibration before interpreting any gap.
      </div>
    </div>
  );
}
