"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type MatchupSummary = {
  team: string;
  opponent: string;
  point_spread: number;
  win_probability: number;
  game_script: string;
  temperature_f: number | null;
  wind_mph: number | null;
  is_dome: boolean;
  weather_impact: string;
  qb_multiplier: number;
  wr_multiplier: number;
  rb_multiplier: number;
  k_multiplier: number;
};

type WeeklySummary = {
  season: number;
  week: number;
  generated_at: string;
  matchups: MatchupSummary[];
  disclaimer: string;
};

const SCRIPT_LABELS: Record<string, { label: string; color: string }> = {
  heavy_favorite: { label: "Heavy Fav", color: "#22c55e" },
  slight_favorite: { label: "Slight Fav", color: "#86efac" },
  toss_up: { label: "Toss-Up", color: "#fbbf24" },
  slight_underdog: { label: "Underdog", color: "#fb923c" },
  heavy_underdog: { label: "Heavy Dog", color: "#ef4444" },
};

const WEATHER_COLORS: Record<string, string> = {
  none: "#6b7280",
  minor: "#ca8a04",
  moderate: "#ea580c",
  severe: "#dc2626",
};

function MiniBar({ value, label }: { value: number; label: string }) {
  const pct = (value - 1) * 100;
  const color = pct > 0 ? "#22c55e" : pct < 0 ? "#ef4444" : "#6b7280";
  const sign = pct > 0 ? "+" : "";
  return (
    <div className="flex flex-col items-center gap-0.5">
      <span className="text-[10px] text-gray-500">{label}</span>
      <span className="text-xs font-mono" style={{ color }}>
        {sign}{pct.toFixed(0)}%
      </span>
    </div>
  );
}

function MatchupCard({ m }: { m: MatchupSummary }) {
  const script = SCRIPT_LABELS[m.game_script] ?? { label: m.game_script, color: "#9ca3af" };
  const weatherColor = WEATHER_COLORS[m.weather_impact] ?? "#6b7280";
  const spreadSign = m.point_spread < 0 ? "" : "+";

  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg p-4 hover:border-gray-500 transition-colors">
      {/* Header */}
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <span className="text-lg font-bold text-white">{m.team}</span>
          <span className="text-gray-500 text-sm">vs</span>
          <span className="text-gray-300 font-semibold">{m.opponent}</span>
        </div>
        <div className="flex items-center gap-2 text-sm">
          <span className="font-mono text-gray-400">{spreadSign}{m.point_spread}</span>
          <span className="font-mono text-gray-300">{(m.win_probability * 100).toFixed(1)}%</span>
        </div>
      </div>

      {/* Script + Weather badges */}
      <div className="flex items-center gap-2 mb-3 flex-wrap">
        <span
          className="px-2 py-0.5 rounded text-xs font-semibold"
          style={{ color: script.color, backgroundColor: script.color + "22" }}
        >
          {script.label}
        </span>
        <span
          className="px-2 py-0.5 rounded text-xs uppercase font-semibold"
          style={{ color: weatherColor, backgroundColor: weatherColor + "22" }}
        >
          {m.is_dome ? "Dome" : m.weather_impact}
        </span>
        {!m.is_dome && m.temperature_f !== null && (
          <span className="text-xs text-gray-500">
            {m.temperature_f}°F · {m.wind_mph}mph
          </span>
        )}
      </div>

      {/* Multiplier row */}
      <div className="flex items-center justify-around bg-gray-800 rounded px-2 py-2">
        <MiniBar value={m.qb_multiplier} label="QB" />
        <div className="w-px h-6 bg-gray-700" />
        <MiniBar value={m.wr_multiplier} label="WR" />
        <div className="w-px h-6 bg-gray-700" />
        <MiniBar value={m.rb_multiplier} label="RB" />
        <div className="w-px h-6 bg-gray-700" />
        <MiniBar value={m.k_multiplier} label="K" />
      </div>
    </div>
  );
}

export default function WeeklySummaryPage() {
  const currentYear = new Date().getFullYear();
  const [season, setSeason] = useState(2024);
  const [week, setWeek] = useState(10);
  const [tempF, setTempF] = useState(55);
  const [wind, setWind] = useState(8);

  const { data, isLoading, error } = useQuery<WeeklySummary>({
    queryKey: ["weekly-summary", season, week, tempF, wind],
    queryFn: async () => {
      const r = await fetch(
        `${API_BASE}/reports/weekly-summary?season=${season}&week=${week}&temperature_f=${tempF}&wind_mph=${wind}`
      );
      if (!r.ok) throw new Error(await r.text());
      return r.json();
    },
    staleTime: 120_000,
  });

  const inputClass = "bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white w-20 focus:outline-none focus:border-blue-500";

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Weekly Summary Report</h1>
        <p className="text-sm text-gray-400 mt-1">
          Pre-game context adjustments across all matchups — game script + weather combined multipliers.
        </p>
      </div>

      {/* Controls */}
      <div className="bg-gray-900 border border-gray-700 rounded-lg p-4">
        <div className="flex items-center gap-6 flex-wrap">
          <div>
            <label className="text-xs text-gray-400 block mb-1">Season</label>
            <input type="number" className={inputClass} value={season}
              onChange={e => setSeason(parseInt(e.target.value) || 2024)} />
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Week</label>
            <input type="number" min="1" max="22" className={inputClass} value={week}
              onChange={e => setWeek(parseInt(e.target.value) || 1)} />
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Outdoor Temp (°F)</label>
            <input type="number" className={inputClass} value={tempF}
              onChange={e => setTempF(parseInt(e.target.value) || 55)} />
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Outdoor Wind (mph)</label>
            <input type="number" min="0" className={inputClass} value={wind}
              onChange={e => setWind(parseInt(e.target.value) || 0)} />
          </div>
        </div>
      </div>

      {/* Results */}
      {isLoading && <p className="text-gray-400 text-sm">Loading report...</p>}
      {error && <p className="text-red-400 text-sm">Error: {String(error)}</p>}
      {data && (
        <div className="space-y-4">
          <div className="flex items-center justify-between text-sm text-gray-500">
            <span>Season {data.season} · Week {data.week} · {data.matchups.length} matchups</span>
            <span>Generated {new Date(data.generated_at).toLocaleTimeString()}</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {data.matchups.map((m, i) => (
              <MatchupCard key={i} m={m} />
            ))}
          </div>

          <p className="text-xs text-gray-600 border-t border-gray-800 pt-3">{data.disclaimer}</p>
        </div>
      )}
    </div>
  );
}
