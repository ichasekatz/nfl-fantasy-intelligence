"use client";

import { useState } from "react";
import { useQuery, useMutation } from "@tanstack/react-query";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface PaperTradingSummary {
  total_bets: number;
  pending_bets: number;
  settled_bets: number;
  wins: number;
  win_rate: number;
  total_pnl: number;
  bankroll: number;
  max_drawdown: number;
  disclaimer: string;
}

interface BetRow {
  contract_id: string;
  player_name: string;
  stat_col: string;
  threshold: number;
  direction: string;
  model_prob: number;
  market_price: number;
  stake: number;
  edge: number;
  outcome: boolean | null;
  pnl: number | null;
  placed_at: string;
}

interface SimResult {
  final_bankroll: number;
  total_bets: number;
  wins: number;
  losses: number;
  win_rate: number;
  total_pnl: number;
  roi: number;
  max_drawdown: number;
  bets: BetRow[];
  disclaimer: string;
}

function pnlColor(v: number | null): string {
  if (v === null) return "var(--text-muted)";
  return v >= 0 ? "#4ECDC4" : "#FF6B35";
}

export default function PaperTradingPage() {
  const [bankroll, setBankroll] = useState(1000);
  const [minEdge, setMinEdge] = useState(0.08);
  const [kellyFrac, setKellyFrac] = useState(0.25);
  const [nBets, setNBets] = useState(50);
  const [simResult, setSimResult] = useState<SimResult | null>(null);

  const { data: summary } = useQuery<PaperTradingSummary>({
    queryKey: ["paper-trading/summary"],
    queryFn: () => fetch(`${API_BASE}/paper-trading/summary`).then((r) => r.json()),
    staleTime: 5 * 60 * 1000,
  });

  const simulate = useMutation({
    mutationFn: () =>
      fetch(`${API_BASE}/paper-trading/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          bankroll,
          min_edge: minEdge,
          kelly_fraction: kellyFrac,
          n_bets: nBets,
          seed: 42,
        }),
      }).then((r) => r.json()),
    onSuccess: (data: SimResult) => setSimResult(data),
  });

  const bets = simResult?.bets ?? [];

  // Bankroll curve
  let running = bankroll;
  const bankrollCurve = [bankroll, ...bets.map((b) => {
    running += b.pnl ?? 0;
    return running;
  })];
  const betIndices = Array.from({ length: bankrollCurve.length }, (_, i) => i);

  return (
    <div style={{ padding: "24px", maxWidth: "1100px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Paper Trading Simulator
      </h1>
      <p className="text-sm mb-2" style={{ color: "var(--text-muted)" }}>
        Simulate prediction market research using synthetic signals. No real money. No real orders.
      </p>
      <div
        className="text-xs mb-6"
        style={{
          color: "#FFD700",
          background: "rgba(255,215,0,0.08)",
          borderRadius: "6px",
          padding: "10px 14px",
          borderLeft: "3px solid #FFD700",
        }}
      >
        Simulation only — synthetic prices and outcomes. Historical market prices are not available without API keys.
        Results do not constitute evidence of a profitable trading strategy.
      </div>

      {/* Live summary */}
      {summary && summary.total_bets > 0 && (
        <div className="card mb-6">
          <div className="text-sm font-semibold mb-3" style={{ color: "var(--text-secondary)" }}>
            Live Bet Log Summary
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "10px" }}>
            {[
              { label: "Total Bets", value: summary.total_bets.toString() },
              { label: "Win Rate", value: `${(summary.win_rate * 100).toFixed(1)}%` },
              { label: "Total P&L", value: `$${summary.total_pnl.toFixed(2)}` },
              { label: "Bankroll", value: `$${summary.bankroll.toFixed(2)}` },
            ].map(({ label, value }) => (
              <div key={label} className="card" style={{ textAlign: "center" }}>
                <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>{label}</div>
                <div className="font-bold text-lg" style={{ color: "var(--text-primary)" }}>{value}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Simulation controls */}
      <div className="card mb-6" style={{ padding: "16px" }}>
        <div className="text-sm font-semibold mb-4" style={{ color: "var(--text-secondary)" }}>
          Simulation Parameters
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: "16px" }}>
          {[
            { label: "Starting Bankroll ($)", value: bankroll, min: 100, max: 100000, step: 100, setter: setBankroll },
            { label: "Number of Signals", value: nBets, min: 10, max: 500, step: 10, setter: setNBets },
          ].map(({ label, value, min, max, step, setter }) => (
            <div key={label}>
              <label className="text-xs font-medium mb-1 block" style={{ color: "var(--text-muted)" }}>
                {label}: <span style={{ color: "var(--text-primary)" }}>{value}</span>
              </label>
              <input
                type="range"
                min={min} max={max} step={step} value={value}
                onChange={(e) => setter(Number(e.target.value))}
                style={{ width: "100%", accentColor: "var(--accent)" }}
              />
            </div>
          ))}
          <div>
            <label className="text-xs font-medium mb-1 block" style={{ color: "var(--text-muted)" }}>
              Min Edge: <span style={{ color: "var(--text-primary)" }}>{(minEdge * 100).toFixed(0)}pp</span>
            </label>
            <input
              type="range" min={0.02} max={0.25} step={0.01} value={minEdge}
              onChange={(e) => setMinEdge(Number(e.target.value))}
              style={{ width: "100%", accentColor: "var(--accent)" }}
            />
          </div>
          <div>
            <label className="text-xs font-medium mb-1 block" style={{ color: "var(--text-muted)" }}>
              Kelly Fraction: <span style={{ color: "var(--text-primary)" }}>{(kellyFrac * 100).toFixed(0)}%</span>
            </label>
            <input
              type="range" min={0.05} max={0.50} step={0.05} value={kellyFrac}
              onChange={(e) => setKellyFrac(Number(e.target.value))}
              style={{ width: "100%", accentColor: "var(--accent)" }}
            />
          </div>
        </div>

        <button
          onClick={() => simulate.mutate()}
          disabled={simulate.isPending}
          style={{
            marginTop: "16px",
            padding: "10px 24px",
            borderRadius: "6px",
            border: "none",
            background: "var(--accent)",
            color: "white",
            cursor: simulate.isPending ? "not-allowed" : "pointer",
            fontWeight: 600,
          }}
        >
          {simulate.isPending ? "Simulating…" : "Run Simulation"}
        </button>
      </div>

      {/* Simulation results */}
      {simResult && (
        <>
          {/* KPI cards */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "10px", marginBottom: "16px" }}>
            {[
              { label: "Final Bankroll", value: `$${simResult.final_bankroll.toFixed(0)}`, color: simResult.total_pnl >= 0 ? "#4ECDC4" : "#FF6B35" },
              { label: "ROI", value: `${(simResult.roi * 100).toFixed(1)}%`, color: simResult.roi >= 0 ? "#4ECDC4" : "#FF6B35" },
              { label: "Win Rate", value: `${(simResult.win_rate * 100).toFixed(1)}%`, color: "var(--text-primary)" },
              { label: "Max Drawdown", value: `${(simResult.max_drawdown * 100).toFixed(1)}%`, color: "#FFD700" },
            ].map(({ label, value, color }) => (
              <div key={label} className="card" style={{ textAlign: "center" }}>
                <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>{label}</div>
                <div className="font-bold text-xl" style={{ color }}>{value}</div>
              </div>
            ))}
          </div>

          {/* Bankroll curve */}
          <div className="card mb-6">
            <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
              Bankroll Curve (Synthetic Simulation)
            </div>
            <Plot
              data={[
                {
                  type: "scatter",
                  mode: "lines",
                  x: betIndices,
                  y: bankrollCurve,
                  line: { color: "#4ECDC4", width: 2 },
                  fill: "tozeroy",
                  fillcolor: "rgba(78,205,196,0.1)",
                },
                {
                  type: "scatter",
                  mode: "lines",
                  x: [0, bankrollCurve.length - 1],
                  y: [bankroll, bankroll],
                  line: { color: "#FF6B35", dash: "dash", width: 1 },
                  showlegend: false,
                },
              ]}
              layout={{
                height: 220,
                paper_bgcolor: "transparent",
                plot_bgcolor: "transparent",
                font: { color: "#c9d1d9", size: 11 },
                xaxis: { title: "Bet #", gridcolor: "#30363d" },
                yaxis: { title: "Bankroll ($)", gridcolor: "#30363d" },
                margin: { t: 10, b: 50, l: 70, r: 10 },
              }}
              config={{ displayModeBar: false }}
              style={{ width: "100%" }}
            />
          </div>

          {/* Bet table */}
          <div className="card">
            <div className="text-sm font-semibold mb-3" style={{ color: "var(--text-secondary)" }}>
              Bet Log ({bets.length} bets)
            </div>
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px" }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid var(--border)" }}>
                    {["Player", "Stat", "Line", "Model P", "Market P", "Edge", "Stake", "Outcome", "P&L"].map((h) => (
                      <th key={h} style={{ padding: "7px 10px", textAlign: "right", color: "var(--text-muted)", fontWeight: 500 }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {bets.slice(0, 50).map((b, i) => (
                    <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                      <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-primary)" }}>{b.player_name}</td>
                      <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-muted)" }}>{b.stat_col}</td>
                      <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-muted)" }}>{b.threshold}</td>
                      <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-secondary)" }}>{(b.model_prob * 100).toFixed(1)}%</td>
                      <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-secondary)" }}>{(b.market_price * 100).toFixed(1)}%</td>
                      <td style={{ padding: "6px 10px", textAlign: "right", color: b.edge > 0 ? "#4ECDC4" : "#FF6B35", fontWeight: 600 }}>
                        {(b.edge * 100).toFixed(1)}pp
                      </td>
                      <td style={{ padding: "6px 10px", textAlign: "right", color: "var(--text-secondary)" }}>${b.stake.toFixed(2)}</td>
                      <td style={{ padding: "6px 10px", textAlign: "right", color: b.outcome ? "#4ECDC4" : "#FF6B35" }}>
                        {b.outcome === null ? "—" : b.outcome ? "W" : "L"}
                      </td>
                      <td style={{ padding: "6px 10px", textAlign: "right", fontWeight: 700, color: pnlColor(b.pnl) }}>
                        {b.pnl !== null ? `$${b.pnl.toFixed(2)}` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="text-xs mt-3" style={{ color: "var(--text-muted)" }}>
            {simResult.disclaimer}
          </div>
        </>
      )}
    </div>
  );
}
