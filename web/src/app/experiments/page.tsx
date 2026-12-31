"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface Experiment {
  id: string;
  name: string;
  status: "running" | "complete" | "failed";
  model: string;
  position: string;
  seasons: string;
  skill_score: number | null;
  mae: number | null;
  created_at: string;
  notes: string;
}

const STATUS_COLOR: Record<string, string> = {
  running: "#FFD700",
  complete: "#2ecc71",
  failed: "#e74c3c",
};

export default function ExperimentsPage() {
  const [filter, setFilter] = useState<"all" | "complete" | "running" | "failed">("all");

  const { data, isLoading, isError } = useQuery<{ experiments: Experiment[] }>({
    queryKey: ["experiments"],
    queryFn: () => fetch(`${API_BASE}/experiments`).then((r) => r.json()),
    retry: false,
  });

  const all = data?.experiments ?? [];
  const filtered = filter === "all" ? all : all.filter((e) => e.status === filter);

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>Experiment Tracker</h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Log of model training runs. Requires experiment logging pipeline.
        </div>
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 20 }}>
        {(["all", "complete", "running", "failed"] as const).map((s) => (
          <button key={s} className={`chip ${filter === s ? "active" : ""}`} onClick={() => setFilter(s)}>
            {s}
            {s !== "all" && all.length > 0 && (
              <span style={{ marginLeft: 5, fontSize: 11, color: STATUS_COLOR[s] }}>
                {all.filter((e) => e.status === s).length}
              </span>
            )}
          </button>
        ))}
      </div>

      {isError && (
        <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
          Experiment endpoint not available. Run pipeline scripts to generate experiment logs.
        </div>
      )}

      {!isError && filtered.length === 0 && !isLoading && (
        <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 40 }}>
          No experiments logged yet. Run <code>scripts/run_comprehensive_benchmark.py</code> with logging enabled.
        </div>
      )}

      {filtered.length > 0 && (
        <div className="card" style={{ padding: 0 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Model</th>
                <th>Position</th>
                <th>Seasons</th>
                <th style={{ textAlign: "right" }}>Skill Score</th>
                <th style={{ textAlign: "right" }}>MAE</th>
                <th>Status</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((e) => (
                <tr key={e.id}>
                  <td style={{ fontWeight: 500 }}>{e.name}</td>
                  <td style={{ fontSize: 12, color: "var(--text-muted)" }}>{e.model}</td>
                  <td>{e.position}</td>
                  <td style={{ fontSize: 12, color: "var(--text-muted)" }}>{e.seasons}</td>
                  <td style={{ textAlign: "right", fontWeight: 700, color: (e.skill_score ?? 0) > 0 ? "var(--good)" : "var(--bad)" }}>
                    {e.skill_score !== null ? e.skill_score.toFixed(3) : "—"}
                  </td>
                  <td style={{ textAlign: "right" }}>{e.mae !== null ? e.mae.toFixed(2) : "—"}</td>
                  <td>
                    <span style={{
                      fontSize: 11, fontWeight: 700, padding: "2px 7px", borderRadius: 4,
                      background: STATUS_COLOR[e.status] + "22",
                      color: STATUS_COLOR[e.status],
                    }}>
                      {e.status}
                    </span>
                  </td>
                  <td style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    {new Date(e.created_at).toLocaleDateString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {filtered.length > 0 && (
        <div className="card" style={{ marginTop: 20, fontSize: 13 }}>
          <div style={{ fontWeight: 600, marginBottom: 8 }}>Best Runs</div>
          {[...filtered].filter((e) => e.skill_score !== null).sort((a, b) => (b.skill_score ?? 0) - (a.skill_score ?? 0)).slice(0, 5).map((e) => (
            <div key={e.id} style={{ display: "flex", justifyContent: "space-between", padding: "4px 0", borderBottom: "1px solid var(--border)" }}>
              <span>{e.name} · {e.model} · {e.position}</span>
              <span style={{ color: "var(--accent-teal)", fontWeight: 600 }}>{e.skill_score?.toFixed(3)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
