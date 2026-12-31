"use client";

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type AdjustedProjectionResult = {
  player_id: string;
  position: string;
  base_projection: number;
  adjusted_projection: number;
  play_probability: number;
  multipliers: Record<string, number>;
  total_multiplier: number;
};

const POSITIONS = ["QB", "WR", "RB", "TE", "K"];
const DESIGNATIONS = ["full", "probable", "questionable", "doubtful", "out"];
const NFL_TEAMS = [
  "ARI","ATL","BAL","BUF","CAR","CHI","CIN","CLE",
  "DAL","DEN","DET","GB","HOU","IND","JAX","KC",
  "LV","LAC","LAR","MIA","MIN","NE","NO","NYG",
  "NYJ","PHI","PIT","SF","SEA","TB","TEN","WAS",
];

function MultiplierChip({ label, value }: { label: string; value: number }) {
  const pct = (value - 1) * 100;
  const color = pct > 1 ? "text-green-400" : pct < -1 ? "text-red-400" : "text-gray-400";
  const sign = pct > 0 ? "+" : "";
  return (
    <div className="bg-gray-800 rounded px-3 py-2 flex flex-col items-center gap-0.5">
      <span className="text-xs text-gray-500 uppercase tracking-wide">{label}</span>
      <span className={`text-sm font-mono font-semibold ${color}`}>{value.toFixed(3)}</span>
      <span className={`text-xs font-mono ${color}`}>{sign}{pct.toFixed(1)}%</span>
    </div>
  );
}

export default function AdjustedProjectionPage() {
  const [playerId, setPlayerId] = useState("player-id-here");
  const [position, setPosition] = useState("WR");
  const [baseProjection, setBaseProjection] = useState(14.5);
  const [team, setTeam] = useState("KC");
  const [opponent, setOpponent] = useState("LV");
  const [spread, setSpread] = useState(0);
  const [tempF, setTempF] = useState(65);
  const [wind, setWind] = useState(10);
  const [isDome, setIsDome] = useState(false);
  const [isRaining, setIsRaining] = useState(false);
  const [isSnowing, setIsSnowing] = useState(false);
  const [designation, setDesignation] = useState("full");

  const mutation = useMutation<AdjustedProjectionResult, Error>({
    mutationFn: async () => {
      const r = await fetch(`${API_BASE}/projections/adjusted-projection`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          player_id: playerId,
          position,
          base_projection: baseProjection,
          team,
          opponent,
          point_spread: spread,
          temperature_f: tempF,
          wind_mph: wind,
          is_dome: isDome,
          is_raining: isRaining,
          is_snowing: isSnowing,
          injury_designation: designation,
        }),
      });
      if (!r.ok) throw new Error(await r.text());
      return r.json();
    },
  });

  const data = mutation.data;
  const selectClass = "bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white focus:outline-none focus:border-blue-500";
  const inputClass = "bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white w-20 focus:outline-none focus:border-blue-500";
  const checkClass = "h-4 w-4 rounded border-gray-600 bg-gray-800 text-blue-500";

  return (
    <div className="p-6 max-w-2xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Context-Adjusted Projection</h1>
        <p className="text-sm text-gray-400 mt-1">
          Apply game script, weather, and availability adjustments to any base projection.
        </p>
      </div>

      <div className="bg-gray-900 border border-gray-700 rounded-lg p-4 space-y-4">
        {/* Player row */}
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="text-xs text-gray-400 block mb-1">Player ID</label>
            <input
              type="text" className="bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm text-white w-full"
              value={playerId} onChange={e => setPlayerId(e.target.value)}
            />
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Position</label>
            <select className={selectClass} value={position} onChange={e => setPosition(e.target.value)}>
              {POSITIONS.map(p => <option key={p} value={p}>{p}</option>)}
            </select>
          </div>
        </div>

        {/* Base + injury */}
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="text-xs text-gray-400 block mb-1">Base Projection (EWM pts)</label>
            <input
              type="number" step="0.5" className={inputClass} value={baseProjection}
              onChange={e => setBaseProjection(parseFloat(e.target.value) || 0)}
            />
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Injury Designation</label>
            <select className={selectClass} value={designation} onChange={e => setDesignation(e.target.value)}>
              {DESIGNATIONS.map(d => <option key={d} value={d}>{d}</option>)}
            </select>
          </div>
        </div>

        {/* Game row */}
        <div className="grid grid-cols-3 gap-4">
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
          <div>
            <label className="text-xs text-gray-400 block mb-1">Spread</label>
            <input
              type="number" step="0.5" className={inputClass} value={spread}
              onChange={e => setSpread(parseFloat(e.target.value) || 0)}
            />
          </div>
        </div>

        {/* Weather row */}
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="text-xs text-gray-400 block mb-1">Temp (°F)</label>
            <input type="number" step="1" className={inputClass} value={tempF}
              onChange={e => setTempF(parseInt(e.target.value) || 65)} disabled={isDome} />
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Wind (mph)</label>
            <input type="number" step="1" min="0" className={inputClass} value={wind}
              onChange={e => setWind(parseInt(e.target.value) || 0)} disabled={isDome} />
          </div>
        </div>

        <div className="flex items-center gap-6">
          <label className="flex items-center gap-2 text-sm text-gray-300">
            <input type="checkbox" className={checkClass} checked={isDome} onChange={e => setIsDome(e.target.checked)} />
            Dome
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

        <button
          className="w-full bg-blue-600 hover:bg-blue-500 text-white rounded py-2 text-sm font-semibold transition-colors"
          onClick={() => mutation.mutate()}
          disabled={mutation.isPending}
        >
          {mutation.isPending ? "Computing..." : "Compute Adjusted Projection"}
        </button>
      </div>

      {mutation.isError && (
        <p className="text-red-400 text-sm">Error: {mutation.error.message}</p>
      )}

      {data && (
        <div className="space-y-4">
          {/* Main result */}
          <div className="bg-gray-900 border border-gray-700 rounded-lg p-5 text-center">
            <div className="text-sm text-gray-400 mb-1">Context-Adjusted Projection</div>
            <div className="text-5xl font-bold text-white">{data.adjusted_projection.toFixed(1)}</div>
            <div className="text-sm text-gray-500 mt-1">pts</div>
            <div className="mt-3 flex items-center justify-center gap-4 text-sm">
              <span className="text-gray-400">
                Base: <span className="text-white font-mono">{data.base_projection.toFixed(1)}</span>
              </span>
              <span className="text-gray-400">
                Total: <span className={`font-mono ${data.total_multiplier > 1 ? "text-green-400" : data.total_multiplier < 1 ? "text-red-400" : "text-gray-300"}`}>
                  ×{data.total_multiplier.toFixed(3)}
                </span>
              </span>
              <span className="text-gray-400">
                Play prob: <span className="text-white font-mono">{(data.play_probability * 100).toFixed(0)}%</span>
              </span>
            </div>
          </div>

          {/* Factor breakdown */}
          <div className="bg-gray-900 border border-gray-700 rounded-lg p-4">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-3">Factor Breakdown</h3>
            <div className="flex gap-3 justify-center flex-wrap">
              {Object.entries(data.multipliers).map(([k, v]) => (
                <MultiplierChip key={k} label={k.replace("_", " ")} value={v} />
              ))}
            </div>
          </div>

          <p className="text-xs text-gray-600">
            Research platform only. Multipliers are model estimates, not financial advice.
          </p>
        </div>
      )}
    </div>
  );
}
