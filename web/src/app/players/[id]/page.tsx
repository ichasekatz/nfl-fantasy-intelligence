"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { use } from "react";
import dynamic from "next/dynamic";
import PosBadge from "@/components/PosBadge";
import MetricCard from "@/components/MetricCard";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface WeeklyRow {
  season: number;
  week: number;
  team: string;
  fantasy_points_hppr: number | null;
  receiving_yards: number | null;
  rushing_yards: number | null;
  passing_yards: number | null;
  targets: number | null;
  receptions: number | null;
  target_share: number | null;
  snap_pct: number | null;
}

interface PlayerDetail {
  player_id: string;
  player_name: string;
  position: string;
  team: string;
  weekly_stats: WeeklyRow[];
  career_games: number;
  career_avg_fantasy_pts: number | null;
}

function rollingMean(arr: (number | null)[], window: number): (number | null)[] {
  return arr.map((_, i) => {
    const slice = arr.slice(Math.max(0, i - window + 1), i + 1).filter((v) => v !== null) as number[];
    return slice.length > 0 ? slice.reduce((a, b) => a + b, 0) / slice.length : null;
  });
}

export default function PlayerDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const [season, setSeason] = useState<number | null>(null);
  const [statTab, setStatTab] = useState<"fantasy" | "receiving" | "rushing" | "opportunity">("fantasy");

  const { data, isLoading, isError } = useQuery<PlayerDetail>({
    queryKey: ["player", id, season],
    queryFn: () =>
      fetch(`${API_BASE}/players/${id}${season ? `?season=${season}` : ""}`).then((r) => {
        if (!r.ok) throw new Error("Not found");
        return r.json();
      }),
    retry: false,
  });

  if (isLoading) return <div style={{ padding: 32, color: "var(--text-muted)" }}>Loading player data…</div>;
  if (isError || !data) return (
    <div style={{ padding: 32 }}>
      <div style={{ color: "var(--warn)", marginBottom: 12 }}>Player not found or backend offline.</div>
      <a href="/players" style={{ color: "var(--accent-teal)" }}>← Back to Player Search</a>
    </div>
  );

  const weekly = data.weekly_stats;
  const seasons = [...new Set(weekly.map((w) => w.season))].sort();

  const labels = weekly.map((w) => `${w.season} W${w.week}`);
  const fp = weekly.map((w) => w.fantasy_points_hppr);
  const roll3fp = rollingMean(fp, 3);

  const statColMap: Record<string, (w: WeeklyRow) => number | null> = {
    fantasy: (w) => w.fantasy_points_hppr,
    receiving: (w) => w.receiving_yards,
    rushing: (w) => w.rushing_yards,
    opportunity: (w) => w.target_share,
  };
  const statLabel: Record<string, string> = {
    fantasy: "Fantasy Pts (H-PPR)",
    receiving: "Receiving Yards",
    rushing: "Rushing Yards",
    opportunity: "Target Share",
  };

  const yVals = weekly.map((w) => statColMap[statTab](w));
  const roll3 = rollingMean(yVals, 3);

  const recentAvg = fp.slice(-5).filter((v) => v !== null).reduce((a, b) => a! + b!, 0)! / Math.max(1, fp.slice(-5).filter((v) => v !== null).length);
  const seasonAvg = data.career_avg_fantasy_pts ?? 0;

  return (
    <div style={{ padding: "24px 32px" }}>
      {/* Header */}
      <div style={{ marginBottom: 20 }}>
        <a href="/players" style={{ color: "var(--text-muted)", fontSize: 13, textDecoration: "none" }}>← Players</a>
        <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 8 }}>
          <h1 style={{ fontSize: 24, fontWeight: 700, margin: 0 }}>{data.player_name}</h1>
          <PosBadge pos={data.position} />
          <span style={{ color: "var(--text-muted)", fontSize: 14 }}>{data.team}</span>
        </div>
      </div>

      {/* Season filter */}
      <div style={{ display: "flex", gap: 8, marginBottom: 20 }}>
        <button className={`chip ${!season ? "active" : ""}`} onClick={() => setSeason(null)}>All Seasons</button>
        {seasons.map((s) => (
          <button key={s} className={`chip ${season === s ? "active" : ""}`} onClick={() => setSeason(s)}>{s}</button>
        ))}
      </div>

      {/* Metrics */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginBottom: 24 }}>
        <MetricCard label="Career Games" value={data.career_games} />
        <MetricCard label="Career Avg FP" value={seasonAvg.toFixed(1)} sub="Half-PPR" />
        <MetricCard label="Last 5 Avg FP" value={recentAvg.toFixed(1)} sub="Recent form" />
        <MetricCard label="Seasons" value={seasons.length} />
      </div>

      {/* Stat tabs */}
      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
        {(["fantasy", "receiving", "rushing", "opportunity"] as const).map((t) => (
          <button key={t} className={`chip ${statTab === t ? "active" : ""}`} onClick={() => setStatTab(t)}>
            {statLabel[t]}
          </button>
        ))}
      </div>

      {/* Chart */}
      <div className="card" style={{ padding: 0, marginBottom: 20 }}>
        <Plot
          data={[
            {
              x: labels,
              y: yVals,
              type: "bar",
              name: statLabel[statTab],
              marker: { color: "rgba(78,205,196,0.5)" },
            },
            {
              x: labels,
              y: roll3,
              type: "scatter",
              mode: "lines",
              name: "L3 Avg",
              line: { color: "#FFD700", width: 2 },
            },
          ]}
          layout={{
            paper_bgcolor: "transparent",
            plot_bgcolor: "#1a1a2e",
            font: { color: "#e0e0e0", size: 11 },
            xaxis: { gridcolor: "#2a3a5e", tickangle: -45, tickfont: { size: 10 } },
            yaxis: { gridcolor: "#2a3a5e", title: statLabel[statTab] },
            legend: { bgcolor: "rgba(0,0,0,0)" },
            margin: { t: 16, r: 16, b: 70, l: 60 },
            height: 320,
            barmode: "overlay",
          }}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: "100%" }}
        />
      </div>

      {/* Game log */}
      <div className="card" style={{ padding: 0 }}>
        <div style={{ padding: "10px 16px", borderBottom: "1px solid var(--border)", fontWeight: 600, fontSize: 14 }}>
          Game Log
        </div>
        <div style={{ maxHeight: 400, overflowY: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Season</th>
                <th>Wk</th>
                <th>Team</th>
                <th style={{ textAlign: "right" }}>FP</th>
                <th style={{ textAlign: "right" }}>Rec Yds</th>
                <th style={{ textAlign: "right" }}>Rush Yds</th>
                <th style={{ textAlign: "right" }}>Pass Yds</th>
                <th style={{ textAlign: "right" }}>Tgt</th>
                <th style={{ textAlign: "right" }}>Rec</th>
                <th style={{ textAlign: "right" }}>Tgt%</th>
              </tr>
            </thead>
            <tbody>
              {[...weekly].reverse().map((w, i) => (
                <tr key={i}>
                  <td style={{ color: "var(--text-muted)" }}>{w.season}</td>
                  <td style={{ color: "var(--text-muted)" }}>{w.week}</td>
                  <td style={{ color: "var(--text-muted)" }}>{w.team}</td>
                  <td style={{ textAlign: "right", fontWeight: 600, color: "var(--accent-teal)" }}>
                    {w.fantasy_points_hppr?.toFixed(1) ?? "—"}
                  </td>
                  <td style={{ textAlign: "right" }}>{w.receiving_yards?.toFixed(0) ?? "—"}</td>
                  <td style={{ textAlign: "right" }}>{w.rushing_yards?.toFixed(0) ?? "—"}</td>
                  <td style={{ textAlign: "right" }}>{w.passing_yards?.toFixed(0) ?? "—"}</td>
                  <td style={{ textAlign: "right" }}>{w.targets?.toFixed(0) ?? "—"}</td>
                  <td style={{ textAlign: "right" }}>{w.receptions?.toFixed(0) ?? "—"}</td>
                  <td style={{ textAlign: "right" }}>
                    {w.target_share !== null ? `${(w.target_share * 100).toFixed(1)}%` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
