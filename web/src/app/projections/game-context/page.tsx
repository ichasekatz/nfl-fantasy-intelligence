"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type GameContextData = {
  team: string;
  opponent: string;
  point_spread: number;
  win_probability: number;
  expected_game_script: string;
  temperature_f: number;
  wind_mph: number;
  is_dome: boolean;
  weather_impact_level: string;
  qb_multiplier: number;
  wr_multiplier: number;
  rb_multiplier: number;
  k_multiplier: number;
  game_script_note: string;
  weather_note: string;
};

const NFL_TEAMS = [
  "ARI","ATL","BAL","BUF","CAR","CHI","CIN","CLE",
  "DAL","DEN","DET","GB","HOU","IND","JAX","KC",
  "LV","LAC","LAR","MIA","MIN","NE","NO","NYG",
  "NYJ","PHI","PIT","SF","SEA","TB","TEN","WAS",
];

function MultiplierBar({ value, label }: { value: number; label: string }) {
  const pct = Math.round((value - 1) * 100);
  const color = pct > 0 ? "bg-green-500" : pct < 0 ? "bg-red-500" : "bg-gray-500";
  const sign = pct > 0 ? "+" : "";
  return (
    <div className="flex items-center gap-3">
      <span className="w-8 text-sm font-mono text-gray-400">{label}</span>
      <div className="flex-1 bg-gray-800 rounded h-5 relative overflow-hidden">
        <div
          className={`absolute top-0 ${pct >= 0 ? "left-1/2" : ""} h-full ${color} opacity-80`}
          style={{
            width: `${Math.abs(pct) * 2}%`,
            ...(pct < 0 ? { right: "50%" } : { left: "50%" }),
          }}
        />
        <div className="absolute inset-0 flex items-center justify-center text-xs font-mono">
          {value.toFixed(3)}
        </div>
      </div>
      <span className={`w-10 text-xs font-mono ${pct > 0 ? "text-green-400" : pct < 0 ? "text-red-400" : "text-gray-400"}`}>
        {sign}{pct}%
      </span>
    </div>
  );
}

function ImpactBadge({ level }: { level: string }) {
  const colors: Record<string, string> = {
    none: "bg-gray-700 text-gray-300",
    minor: "bg-yellow-900 text-yellow-300",
    moderate: "bg-orange-900 text-orange-300",
    severe: "bg-red-900 text-red-300",
  };
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-semibold uppercase ${colors[level] ?? colors.none}`}>
      {level}
    </span>
  );
}

function ScriptBadge({ script }: { script: string }) {
  const labels: Record<string, [string, string]> = {
    heavy_favorite: ["Heavy Fav", "text-green-400"],
    slight_favorite: ["Slight Fav", "text-green-300"],
    toss_up: ["Toss-Up", "text-yellow-300"],
    slight_underdog: ["Slight Dog", "text-orange-300"],
    heavy_underdog: ["Heavy Dog", "text-red-400"],
  };
  const [label, color] = labels[script] ?? [script, "text-gray-300"];
  return <span className={`font-semibold ${color}`}>{label}</span>;
}

export default function GameContextPage() {
  const [team, setTeam] = useState("KC");
  const [opponent, setOpponent] = useState("LV");
  const [spread, setSpread] = useState(0);
  const [tempF, setTempF] = useState(65);
  const [wind, setWind] = useState(10);
  const [isDome, setIsDome] = useState(false);
  const [isRaining, setIsRaining] = useState(false);
  const [isSnowing, setIsSnowing] = useState(false);

  const params = new URLSearchParams({
    team,
    opponent,
    point_spread: spread.toString(),
    temperature_f: tempF.toString(),
    wind_mph: wind.toString(),
    is_dome: isDome.toString(),
    is_raining: isRaining.toString(),
    is_snowing: isSnowing.toString(),
  });

  const { data, isLoading, error } = useQuery<GameContextData>({
    queryKey: ["game-context", team, opponent, spread, tempF, wind, isDome, isRaining, isSnowing],
    queryFn: async () => {
      const r = await fetch(`${API_BASE}/projections/game-context?${params}`);
      if (!r.ok) throw new Error(await r.text());
      return r.json();
    },
    staleTime: 60_000,
  });

  const selectClass = "bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-blue-500";
  const inputClass = "bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white w-20 focus:outline-none focus:border-blue-500";
  const checkClass = "h-4 w-4 rounded border-gray-600 bg-gray-800 text-blue-500";

  return (
    <div className="p-6 max-w-2xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Game Context Adjuster</h1>
        <p className="text-sm text-gray-400 mt-1">
          Combined game-script + weather multipliers for pre-game projection adjustment.
        </p>
      </div>

      {/* Controls */}
      <div className="bg-gray-900 border border-gray-700 rounded-lg p-4 space-y-4">
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="text-xs text-gray-400 block mb-1">Team</label>
            <select className={selectClass} value={team} onChange={e => setTeam(e.target.value)}>
              {NFL_TEAMS.map(t => <option key={t} value={t}>{t}</option>)}
            </select>
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Opponent</label>
            <select className={selectClass} value={opponent} onChange={e => setOpponent(e.target.value)}>
              {NFL_TEAMS.map(t => <option key={t} value={t}>{t}</option>)}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-4">
          <div>
            <label className="text-xs text-gray-400 block mb-1">Point Spread</label>
            <input
              type="number" step="0.5" className={inputClass} value={spread}
              onChange={e => setSpread(parseFloat(e.target.value) || 0)}
            />
            <span className="text-xs text-gray-500 ml-1">neg = fav</span>
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Temp (°F)</label>
            <input
              type="number" step="1" className={inputClass} value={tempF}
              onChange={e => setTempF(parseInt(e.target.value) || 65)}
              disabled={isDome}
            />
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Wind (mph)</label>
            <input
              type="number" step="1" min="0" className={inputClass} value={wind}
              onChange={e => setWind(parseInt(e.target.value) || 0)}
              disabled={isDome}
            />
          </div>
        </div>

        <div className="flex items-center gap-6">
          <label className="flex items-center gap-2 text-sm text-gray-300">
            <input type="checkbox" className={checkClass} checked={isDome} onChange={e => setIsDome(e.target.checked)} />
            Indoor Dome
          </label>
          <label className={`flex items-center gap-2 text-sm ${isDome ? "text-gray-600" : "text-gray-300"}`}>
            <input type="checkbox" className={checkClass} checked={isRaining} onChange={e => setIsRaining(e.target.checked)} disabled={isDome} />
            Rain
          </label>
          <label className={`flex items-center gap-2 text-sm ${isDome ? "text-gray-600" : "text-gray-300"}`}>
            <input type="checkbox" className={checkClass} checked={isSnowing} onChange={e => setIsSnowing(e.target.checked)} disabled={isDome} />
            Snow
          </label>
        </div>
      </div>

      {/* Results */}
      {isLoading && <p className="text-gray-400 text-sm">Computing adjustments...</p>}
      {error && <p className="text-red-400 text-sm">Error: {String(error)}</p>}
      {data && (
        <div className="space-y-4">
          {/* Summary row */}
          <div className="bg-gray-900 border border-gray-700 rounded-lg p-4">
            <div className="flex items-center justify-between flex-wrap gap-3">
              <div>
                <span className="text-lg font-bold text-white">{data.team}</span>
                <span className="text-gray-500 mx-2">vs</span>
                <span className="text-gray-300 font-semibold">{data.opponent}</span>
              </div>
              <div className="flex items-center gap-3">
                <span className="text-sm text-gray-400">Script:</span>
                <ScriptBadge script={data.expected_game_script} />
                <span className="text-sm text-gray-400 ml-2">Win prob:</span>
                <span className="font-mono text-white">{(data.win_probability * 100).toFixed(1)}%</span>
              </div>
            </div>

            <div className="flex items-center gap-3 mt-2">
              <span className="text-sm text-gray-400">Weather:</span>
              <ImpactBadge level={data.weather_impact_level} />
              {data.is_dome && <span className="text-xs text-blue-400">🏟 Dome</span>}
              {!data.is_dome && (
                <span className="text-xs text-gray-400">
                  {data.temperature_f}°F · {data.wind_mph}mph
                </span>
              )}
            </div>
          </div>

          {/* Multipliers */}
          <div className="bg-gray-900 border border-gray-700 rounded-lg p-4 space-y-3">
            <h3 className="text-sm font-semibold text-gray-300 uppercase tracking-wide">
              Projection Multipliers
            </h3>
            <MultiplierBar value={data.qb_multiplier} label="QB" />
            <MultiplierBar value={data.wr_multiplier} label="WR" />
            <MultiplierBar value={data.rb_multiplier} label="RB" />
            <MultiplierBar value={data.k_multiplier} label="K" />
          </div>

          {/* Notes */}
          <div className="bg-gray-900 border border-gray-700 rounded-lg p-4 space-y-2">
            <p className="text-xs text-gray-400">{data.game_script_note}</p>
            <p className="text-xs text-gray-400">{data.weather_note}</p>
          </div>
        </div>
      )}
    </div>
  );
}
