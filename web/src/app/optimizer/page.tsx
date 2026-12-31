"use client";

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Player = {
  player_id: string;
  player_name: string;
  position: string;
  team: string;
  salary: number;
  projected_points: number;
  ownership_pct?: number;
};

type LineupResult = {
  players: Player[];
  total_salary: number;
  total_projected_points: number;
  is_valid: boolean;
  validation_error: string;
  disclaimer: string;
};

const DEMO_SLATE: Player[] = [
  { player_id: "qb1", player_name: "Patrick Mahomes", position: "QB", team: "KC", salary: 8400, projected_points: 28.5 },
  { player_id: "qb2", player_name: "Josh Allen", position: "QB", team: "BUF", salary: 8200, projected_points: 27.8 },
  { player_id: "rb1", player_name: "Christian McCaffrey", position: "RB", team: "SF", salary: 8800, projected_points: 24.2 },
  { player_id: "rb2", player_name: "Jahmyr Gibbs", position: "RB", team: "DET", salary: 7600, projected_points: 20.5 },
  { player_id: "rb3", player_name: "Tony Pollard", position: "RB", team: "TEN", salary: 6400, projected_points: 16.3 },
  { player_id: "rb4", player_name: "Rachaad White", position: "RB", team: "TB", salary: 5800, projected_points: 14.1 },
  { player_id: "wr1", player_name: "Tyreek Hill", position: "WR", team: "MIA", salary: 8600, projected_points: 22.4 },
  { player_id: "wr2", player_name: "Stefon Diggs", position: "WR", team: "BUF", salary: 7800, projected_points: 20.1 },
  { player_id: "wr3", player_name: "Amon-Ra St. Brown", position: "WR", team: "DET", salary: 7200, projected_points: 18.7 },
  { player_id: "wr4", player_name: "DeAndre Hopkins", position: "WR", team: "TEN", salary: 6200, projected_points: 15.9 },
  { player_id: "wr5", player_name: "Mike Evans", position: "WR", team: "TB", salary: 5900, projected_points: 14.5 },
  { player_id: "te1", player_name: "Travis Kelce", position: "TE", team: "KC", salary: 8000, projected_points: 19.3 },
  { player_id: "te2", player_name: "Sam LaPorta", position: "TE", team: "DET", salary: 5600, projected_points: 13.2 },
  { player_id: "te3", player_name: "Evan Engram", position: "TE", team: "JAX", salary: 5400, projected_points: 12.4 },
  { player_id: "dst1", player_name: "San Francisco 49ers", position: "DST", team: "SF", salary: 5200, projected_points: 11.5 },
  { player_id: "dst2", player_name: "Dallas Cowboys", position: "DST", team: "DAL", salary: 4800, projected_points: 9.8 },
  { player_id: "dst3", player_name: "Buffalo Bills", position: "DST", team: "BUF", salary: 4600, projected_points: 9.2 },
];

const POS_COLORS: Record<string, string> = {
  QB: "text-red-400 bg-red-900/30",
  RB: "text-green-400 bg-green-900/30",
  WR: "text-blue-400 bg-blue-900/30",
  TE: "text-yellow-400 bg-yellow-900/30",
  DST: "text-purple-400 bg-purple-900/30",
};

function PlayerRow({ p, onToggle, selected }: { p: Player; onToggle: () => void; selected: boolean }) {
  const val = (p.projected_points / (p.salary / 1000)).toFixed(2);
  return (
    <tr
      className={`cursor-pointer transition-colors ${selected ? "bg-blue-900/30" : "hover:bg-gray-800"}`}
      onClick={onToggle}
    >
      <td className="px-3 py-2">
        <input type="checkbox" checked={selected} onChange={onToggle} className="h-4 w-4" />
      </td>
      <td className="px-3 py-2">
        <span className={`px-1.5 py-0.5 rounded text-xs font-bold ${POS_COLORS[p.position] ?? "text-gray-400"}`}>
          {p.position}
        </span>
      </td>
      <td className="px-3 py-2 text-sm text-white">{p.player_name}</td>
      <td className="px-3 py-2 text-xs text-gray-400">{p.team}</td>
      <td className="px-3 py-2 text-sm font-mono text-gray-300">${p.salary.toLocaleString()}</td>
      <td className="px-3 py-2 text-sm font-mono text-white">{p.projected_points.toFixed(1)}</td>
      <td className="px-3 py-2 text-xs font-mono text-gray-400">{val}</td>
    </tr>
  );
}

export default function OptimizerPage() {
  const [slate, setSlate] = useState<Player[]>(DEMO_SLATE);
  const [excluded, setExcluded] = useState<Set<string>>(new Set());

  const mutation = useMutation<LineupResult, Error>({
    mutationFn: async () => {
      const availableSlate = slate.filter(p => !excluded.has(p.player_id));
      const r = await fetch(`${API_BASE}/optimizer/lineup`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(availableSlate),
      });
      if (!r.ok) throw new Error(await r.text());
      return r.json();
    },
  });

  const toggleExclude = (pid: string) => {
    setExcluded(prev => {
      const next = new Set(prev);
      if (next.has(pid)) next.delete(pid);
      else next.add(pid);
      return next;
    });
  };

  const data = mutation.data;
  const linedUpIds = new Set(data?.players.map(p => p.player_id) ?? []);

  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">DFS Lineup Optimizer</h1>
        <p className="text-sm text-gray-400 mt-1">
          Research / simulation tool. Greedy value-per-dollar selection · DraftKings Classic · $50k cap.
        </p>
      </div>

      <div className="flex gap-3">
        <button
          className="bg-blue-600 hover:bg-blue-500 text-white rounded px-4 py-2 text-sm font-semibold transition-colors"
          onClick={() => mutation.mutate()}
          disabled={mutation.isPending}
        >
          {mutation.isPending ? "Optimizing..." : "Build Optimal Lineup"}
        </button>
        <button
          className="bg-gray-700 hover:bg-gray-600 text-gray-200 rounded px-4 py-2 text-sm transition-colors"
          onClick={() => { setExcluded(new Set()); mutation.reset(); }}
        >
          Reset
        </button>
        <span className="text-xs text-gray-500 self-center">
          {excluded.size > 0 && `${excluded.size} player(s) excluded`}
        </span>
      </div>

      {/* Optimal Lineup */}
      {data && (
        <div className={`rounded-lg border p-4 ${data.is_valid ? "border-green-700 bg-green-900/10" : "border-red-700 bg-red-900/10"}`}>
          <div className="flex items-center justify-between mb-3">
            <h3 className="font-semibold text-white">
              {data.is_valid ? "Optimal Lineup" : `Invalid Lineup: ${data.validation_error}`}
            </h3>
            {data.is_valid && (
              <div className="flex gap-4 text-sm">
                <span className="text-gray-400">
                  Salary: <span className="text-white font-mono">${data.total_salary.toLocaleString()}</span>
                  <span className="text-gray-600"> / $50,000</span>
                </span>
                <span className="text-gray-400">
                  Proj: <span className="text-green-400 font-mono font-bold">{data.total_projected_points.toFixed(1)} pts</span>
                </span>
              </div>
            )}
          </div>
          {data.is_valid && (
            <div className="flex flex-wrap gap-2">
              {data.players.map(p => (
                <div key={p.player_id} className="bg-gray-800 rounded px-3 py-1.5 flex items-center gap-2">
                  <span className={`text-xs font-bold px-1 rounded ${POS_COLORS[p.position] ?? "text-gray-400"}`}>
                    {p.position}
                  </span>
                  <span className="text-sm text-white">{p.player_name}</span>
                  <span className="text-xs text-gray-500">{p.projected_points.toFixed(1)}</span>
                </div>
              ))}
            </div>
          )}
          <p className="text-xs text-gray-600 mt-3">{data.disclaimer}</p>
        </div>
      )}

      {mutation.isError && (
        <p className="text-red-400 text-sm">Error: {mutation.error.message}</p>
      )}

      {/* Slate table */}
      <div className="bg-gray-900 border border-gray-700 rounded-lg overflow-hidden">
        <div className="px-4 py-2 border-b border-gray-700 text-xs text-gray-400 uppercase tracking-wide flex justify-between">
          <span>Player Slate — click to exclude</span>
          <span>{slate.length} players</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left">
            <thead>
              <tr className="border-b border-gray-700">
                {["", "Pos", "Player", "Team", "Salary", "Proj", "Val/k"].map(h => (
                  <th key={h} className="px-3 py-2 text-xs text-gray-500 uppercase tracking-wide">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {slate.map(p => (
                <PlayerRow
                  key={p.player_id}
                  p={p}
                  selected={!excluded.has(p.player_id)}
                  onToggle={() => toggleExclude(p.player_id)}
                />
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
