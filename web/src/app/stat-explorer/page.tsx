"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";
import { useCurrentSeason } from "@/lib/useCurrentSeason";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const STAT_OPTIONS = [
  "passing_yards", "rushing_yards", "receiving_yards",
  "completions", "attempts", "carries", "targets", "receptions",
  "passing_tds", "rushing_tds", "receiving_tds", "interceptions",
  "fantasy_points_hppr", "fantasy_points_std", "fantasy_points_ppr",
];

const POSITION_OPTIONS = ["QB", "RB", "WR", "TE"];

interface PlayerRow {
  player_id: string;
  player_name: string;
  position: string;
  team: string;
  season: number;
  week?: number;
}

interface DistributionData {
  player_id: string;
  player_name: string;
  stat_col: string;
  season: number;
  week: number;
  mean: number;
  median: number;
  std: number;
  p10: number;
  p25: number;
  p75: number;
  p90: number;
  prob_zero: number;
  quantiles: { quantile: number; value: number }[];
  n_historical_games: number;
  warning?: string;
}

export default function StatExplorerPage() {
  const currentSeason = useCurrentSeason();
  const [position, setPosition] = useState("WR");
  const [statCol, setStatCol] = useState("receiving_yards");
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const { data: players } = useQuery<PlayerRow[]>({
    queryKey: ["players/list", position, currentSeason.season],
    queryFn: () =>
      fetch(`${API_BASE}/players?position=${position}&season=${currentSeason.season}&limit=100`)
        .then((r) => r.json())
        .then((d) => d.players ?? []),
  });

  const { data: dist, isLoading: distLoading } = useQuery<DistributionData>({
    queryKey: ["distributions/player", selectedId, statCol, currentSeason.season, currentSeason.week],
    queryFn: () =>
      fetch(
        `${API_BASE}/distributions/player?player_id=${selectedId}&stat_col=${statCol}&season=${currentSeason.season}&week=${currentSeason.week}`
      ).then((r) => {
        if (!r.ok) throw new Error("Distribution unavailable");
        return r.json();
      }),
    enabled: !!selectedId,
    retry: false,
  });

  const pdfX = dist
    ? Array.from({ length: 100 }, (_, i) => dist.p10 + (i / 99) * (dist.p90 - dist.p10))
    : [];

  function gaussianPDF(x: number, mu: number, sigma: number): number {
    const z = (x - mu) / sigma;
    return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
  }

  const pdfY = pdfX.map((x) => (dist ? gaussianPDF(x, dist.mean, dist.std) : 0));

  return (
    <div style={{ padding: "24px", maxWidth: "1100px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Player Stat Explorer
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Browse individual stat distributions. Select position, stat, and player.
      </p>

      {/* Filter bar */}
      <div style={{ display: "flex", gap: "12px", flexWrap: "wrap", marginBottom: "20px" }}>
        {POSITION_OPTIONS.map((p) => (
          <button
            key={p}
            onClick={() => { setPosition(p); setSelectedId(null); }}
            style={{
              padding: "6px 14px",
              borderRadius: "16px",
              border: "1px solid var(--border)",
              background: position === p ? "var(--accent)" : "var(--bg-secondary)",
              color: position === p ? "white" : "var(--text-muted)",
              cursor: "pointer",
              fontSize: "13px",
              fontWeight: position === p ? 600 : 400,
            }}
          >
            {p}
          </button>
        ))}

        <select
          style={{
            background: "var(--bg-secondary)",
            border: "1px solid var(--border)",
            borderRadius: "8px",
            padding: "6px 12px",
            color: "var(--text-primary)",
            fontSize: "13px",
            marginLeft: "auto",
          }}
          value={statCol}
          onChange={(e) => setStatCol(e.target.value)}
        >
          {STAT_OPTIONS.map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "240px 1fr", gap: "20px" }}>
        {/* Player list */}
        <div
          className="card"
          style={{ padding: "0", maxHeight: "600px", overflowY: "auto" }}
        >
          <div style={{ padding: "10px 14px", fontSize: "11px", fontWeight: 600, color: "var(--text-muted)", borderBottom: "1px solid var(--border)" }}>
            {players?.length ?? 0} Players — {position}
          </div>
          {(players ?? []).map((p) => (
            <div
              key={p.player_id}
              onClick={() => setSelectedId(p.player_id)}
              style={{
                padding: "9px 14px",
                cursor: "pointer",
                background: selectedId === p.player_id ? "rgba(88,166,255,0.1)" : "transparent",
                borderLeft: selectedId === p.player_id ? "3px solid var(--accent)" : "3px solid transparent",
                borderBottom: "1px solid var(--border)",
              }}
            >
              <div className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
                {p.player_name}
              </div>
              <div className="text-xs" style={{ color: "var(--text-muted)" }}>
                {p.team} · {p.position}
              </div>
            </div>
          ))}
          {!players && (
            <div style={{ padding: "14px", color: "var(--text-muted)", fontSize: "13px" }}>
              Loading players…
            </div>
          )}
        </div>

        {/* Distribution panel */}
        <div>
          {!selectedId && (
            <div
              className="card"
              style={{ display: "flex", alignItems: "center", justifyContent: "center", height: "300px", color: "var(--text-muted)" }}
            >
              Select a player to view their stat distribution
            </div>
          )}

          {selectedId && distLoading && (
            <div className="card" style={{ color: "var(--text-muted)", padding: "24px" }}>
              Computing distribution…
            </div>
          )}

          {dist && (
            <>
              {/* Metric cards */}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "10px", marginBottom: "16px" }}>
                {[
                  { label: "Mean", value: dist.mean.toFixed(1) },
                  { label: "Std Dev", value: dist.std.toFixed(1) },
                  { label: "P10 / P90", value: `${dist.p10.toFixed(0)} – ${dist.p90.toFixed(0)}` },
                  { label: "P(zero)", value: `${(dist.prob_zero * 100).toFixed(1)}%` },
                ].map(({ label, value }) => (
                  <div key={label} className="card" style={{ textAlign: "center", padding: "12px" }}>
                    <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>{label}</div>
                    <div className="font-bold text-lg" style={{ color: "var(--text-primary)" }}>{value}</div>
                  </div>
                ))}
              </div>

              {/* PDF plot */}
              <div className="card mb-4">
                <div className="text-sm font-semibold mb-2" style={{ color: "var(--text-secondary)" }}>
                  {dist.player_name} · {statCol} distribution
                  <span className="text-xs font-normal ml-2" style={{ color: "var(--text-muted)" }}>
                    ({dist.n_historical_games} historical games)
                  </span>
                </div>
                {dist.warning && (
                  <div className="text-xs mb-2" style={{ color: "#FFD700" }}>⚠ {dist.warning}</div>
                )}
                <Plot
                  data={[
                    {
                      type: "scatter",
                      mode: "lines",
                      x: pdfX,
                      y: pdfY,
                      fill: "tozeroy",
                      fillcolor: "rgba(78,205,196,0.2)",
                      line: { color: "#4ECDC4", width: 2 },
                      name: "PDF",
                    },
                    {
                      type: "scatter",
                      mode: "markers",
                      x: dist.quantiles.map((q) => q.value),
                      y: dist.quantiles.map((q) => gaussianPDF(q.value, dist.mean, dist.std)),
                      marker: { color: "#FFD700", size: 7 },
                      name: "Quantiles",
                      text: dist.quantiles.map((q) => `Q${(q.quantile * 100).toFixed(0)}: ${q.value.toFixed(1)}`),
                      hovertemplate: "%{text}<extra></extra>",
                    },
                  ]}
                  layout={{
                    height: 240,
                    paper_bgcolor: "transparent",
                    plot_bgcolor: "transparent",
                    font: { color: "#c9d1d9", size: 11 },
                    xaxis: { title: statCol, gridcolor: "#30363d" },
                    yaxis: { title: "Density", gridcolor: "#30363d" },
                    margin: { t: 10, b: 50, l: 55, r: 10 },
                    legend: { x: 0.7, y: 1, bgcolor: "transparent" },
                  }}
                  config={{ displayModeBar: false }}
                  style={{ width: "100%" }}
                />
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
