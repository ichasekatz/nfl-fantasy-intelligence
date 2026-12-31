"use client";

import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export default function MarketsHistoryPage() {
  const { data, isLoading } = useQuery({
    queryKey: ["markets/history"],
    queryFn: () =>
      fetch(`${API_BASE}/predictability/history?stat_col=fantasy_points_hppr`)
        .then((r) => r.json())
        .catch(() => ({ rows: [], mae: 0, bias: 0, n: 0 })),
    staleTime: 15 * 60 * 1000,
  });

  return (
    <div style={{ padding: "24px", maxWidth: "900px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Historical Market Data
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Archives of market price observations. Historical Kalshi/Polymarket data is recorded
        at fetch time — no fabricated historical quotes.
      </p>

      {/* Research methodology */}
      <div className="card mb-6" style={{ borderLeft: "3px solid var(--accent)" }}>
        <div className="font-semibold mb-2" style={{ color: "var(--text-primary)" }}>Research Methodology</div>
        <ul className="text-sm" style={{ color: "var(--text-muted)", lineHeight: "1.8" }}>
          <li>All market quotes are recorded at their actual fetch timestamp</li>
          <li>No historical market prices are fabricated or back-filled</li>
          <li>Walk-forward simulation uses only prices available before prediction</li>
          <li>Order book depth not available for periods before active API collection</li>
          <li>Simulated fills are marked as approximate when depth is unavailable</li>
          <li>Market data is separated from model training features</li>
        </ul>
      </div>

      {/* Validation requirements */}
      <div className="card mb-6">
        <div className="font-semibold mb-3" style={{ color: "var(--text-primary)" }}>Scientific Validity Requirements</div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px" }}>
          {[
            { label: "Look-ahead bias", status: "prevented", detail: "All predictions use t-1 data" },
            { label: "Market data for training", status: "prevented", detail: "Market data kept in comparison layer only" },
            { label: "Fabricated quotes", status: "prevented", detail: "Only live API responses stored" },
            { label: "Order book assumptions", status: "flagged", detail: "Approximate when depth unavailable" },
            { label: "Settlement rule verification", status: "required", detail: "Manual review before comparison" },
            { label: "Fee modeling", status: "included", detail: "~7% Kalshi fee on profit included" },
          ].map(({ label, status, detail }) => (
            <div
              key={label}
              style={{
                padding: "10px 14px",
                background: "var(--bg-tertiary)",
                borderRadius: "6px",
                borderLeft: `3px solid ${status === "prevented" ? "#4ECDC4" : status === "flagged" ? "#FFD700" : "#A8E063"}`,
              }}
            >
              <div className="text-sm font-medium mb-0.5" style={{ color: "var(--text-primary)" }}>{label}</div>
              <div className="text-xs" style={{ color: "var(--text-muted)" }}>{detail}</div>
              <div
                className="text-xs font-medium mt-1"
                style={{
                  color: status === "prevented" ? "#4ECDC4" : status === "flagged" ? "#FFD700" : "#A8E063",
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                }}
              >
                {status}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Collection status */}
      <div className="card">
        <div className="font-semibold mb-3" style={{ color: "var(--text-primary)" }}>Data Collection Status</div>
        <div className="text-sm mb-4" style={{ color: "var(--text-muted)" }}>
          Market quote collection begins when API keys are configured. Historical data
          accumulates over time — no data is available before first configuration.
        </div>
        <div style={{ display: "flex", gap: "12px" }}>
          <div className="card" style={{ flex: 1, textAlign: "center" }}>
            <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Kalshi Quotes</div>
            <div className="font-bold text-xl" style={{ color: "var(--text-primary)" }}>0</div>
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>No API key</div>
          </div>
          <div className="card" style={{ flex: 1, textAlign: "center" }}>
            <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Polymarket Quotes</div>
            <div className="font-bold text-xl" style={{ color: "var(--text-primary)" }}>0</div>
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>No API key</div>
          </div>
          <div className="card" style={{ flex: 1, textAlign: "center" }}>
            <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Collection Since</div>
            <div className="font-bold" style={{ color: "var(--text-muted)" }}>—</div>
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>Not started</div>
          </div>
        </div>
        <div className="text-xs mt-4" style={{ color: "var(--text-muted)" }}>
          To enable: set <code>KALSHI_API_KEY</code> in your environment. See docs/DEPLOYMENT.md.
        </div>
      </div>
    </div>
  );
}
