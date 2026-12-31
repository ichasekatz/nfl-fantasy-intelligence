"use client";

import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface ReportFile {
  name: string;
  ext: string;
  size_kb: number;
  url: string;
}

interface ReportListResponse {
  reports: ReportFile[];
}

interface GenerateResult {
  name: string;
  files: string[];
  message: string;
}

const EXT_ICONS: Record<string, string> = { html: "🌐", md: "📄", csv: "📊" };
const EXT_LABELS: Record<string, string> = { html: "HTML", md: "Markdown", csv: "CSV" };

export default function ReportsPage() {
  const [position, setPosition] = useState("WR");
  const [generating, setGenerating] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<GenerateResult | null>(null);
  const qc = useQueryClient();

  const { data: listData, isLoading } = useQuery<ReportListResponse>({
    queryKey: ["reports/list"],
    queryFn: () => fetch(`${API_BASE}/reports/list`).then((r) => r.json()),
    staleTime: 60 * 1000,
  });

  async function generate(type: "predictability" | "calibration") {
    setGenerating(type);
    setLastResult(null);
    try {
      const r = await fetch(`${API_BASE}/reports/${type}?position=${position}`, { method: "POST" });
      const data: GenerateResult = await r.json();
      setLastResult(data);
      qc.invalidateQueries({ queryKey: ["reports/list"] });
    } catch (e) {
      setLastResult({ name: type, files: [], message: `Error: ${e}` });
    } finally {
      setGenerating(null);
    }
  }

  const reports = listData?.reports ?? [];
  const grouped = reports.reduce<Record<string, ReportFile[]>>((acc, r) => {
    if (!acc[r.name]) acc[r.name] = [];
    acc[r.name].push(r);
    return acc;
  }, {});

  return (
    <div style={{ padding: "24px", maxWidth: "900px" }}>
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Research Reports
      </h1>
      <p className="text-sm mb-6" style={{ color: "var(--text-muted)" }}>
        Generate downloadable HTML, Markdown, and CSV reports from walk-forward prediction data.
      </p>

      {/* Generate panel */}
      <div className="card mb-6" style={{ padding: "16px" }}>
        <div className="text-sm font-semibold mb-4" style={{ color: "var(--text-secondary)" }}>
          Generate Report
        </div>
        <div style={{ display: "flex", gap: "10px", flexWrap: "wrap", alignItems: "center", marginBottom: "16px" }}>
          <div>
            <div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>Position</div>
            <div style={{ display: "flex", gap: "6px" }}>
              {["QB", "RB", "WR", "TE"].map((p) => (
                <button key={p} onClick={() => setPosition(p)}
                  style={{
                    padding: "5px 12px", borderRadius: "12px",
                    border: "1px solid var(--border)",
                    background: position === p ? "var(--accent)" : "var(--bg-tertiary)",
                    color: position === p ? "white" : "var(--text-muted)",
                    cursor: "pointer", fontSize: "12px",
                  }}>{p}</button>
              ))}
            </div>
          </div>
        </div>

        <div style={{ display: "flex", gap: "10px", flexWrap: "wrap" }}>
          {[
            { type: "predictability" as const, label: "Predictability Report", desc: "Skill scores, MAE, bias per player/stat" },
            { type: "calibration" as const, label: "Calibration Report", desc: "Interval coverage at 50/80/90% levels" },
          ].map(({ type, label, desc }) => (
            <button
              key={type}
              onClick={() => generate(type)}
              disabled={generating !== null}
              style={{
                padding: "12px 18px",
                borderRadius: "8px",
                border: "1px solid var(--border)",
                background: generating === type ? "var(--accent)" : "var(--bg-tertiary)",
                color: generating === type ? "white" : "var(--text-primary)",
                cursor: generating !== null ? "not-allowed" : "pointer",
                textAlign: "left",
                opacity: generating !== null && generating !== type ? 0.6 : 1,
              }}
            >
              <div className="font-semibold text-sm">{label}</div>
              <div className="text-xs mt-1" style={{ color: generating === type ? "rgba(255,255,255,0.7)" : "var(--text-muted)" }}>
                {generating === type ? "Generating…" : desc}
              </div>
            </button>
          ))}
        </div>

        {lastResult && (
          <div
            className="text-sm mt-4"
            style={{
              color: lastResult.files.length > 0 ? "#4ECDC4" : "#FF6B35",
              borderLeft: `3px solid ${lastResult.files.length > 0 ? "#4ECDC4" : "#FF6B35"}`,
              paddingLeft: "10px",
            }}
          >
            {lastResult.message}
          </div>
        )}
      </div>

      {/* File list */}
      <div className="card">
        <div className="text-sm font-semibold mb-4" style={{ color: "var(--text-secondary)" }}>
          Available Reports
        </div>
        {isLoading ? (
          <div className="text-sm" style={{ color: "var(--text-muted)", padding: "24px", textAlign: "center" }}>Loading…</div>
        ) : Object.keys(grouped).length === 0 ? (
          <div className="text-sm" style={{ color: "var(--text-muted)", padding: "24px", textAlign: "center" }}>
            No reports generated yet. Use the panel above to generate your first report.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
            {Object.entries(grouped).map(([name, files]) => (
              <div key={name} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: "1px solid var(--border)", paddingBottom: "10px" }}>
                <div>
                  <div className="font-medium text-sm" style={{ color: "var(--text-primary)" }}>
                    {name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}
                  </div>
                  <div className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>
                    {files.map((f) => `${f.ext.toUpperCase()} ${f.size_kb}KB`).join(" · ")}
                  </div>
                </div>
                <div style={{ display: "flex", gap: "6px" }}>
                  {files.map((f) => (
                    <a
                      key={f.ext}
                      href={`${API_BASE}${f.url}`}
                      download
                      style={{
                        padding: "5px 10px",
                        borderRadius: "6px",
                        border: "1px solid var(--border)",
                        background: "var(--bg-tertiary)",
                        color: "var(--accent)",
                        fontSize: "12px",
                        textDecoration: "none",
                        display: "flex",
                        gap: "4px",
                        alignItems: "center",
                      }}
                    >
                      <span>{EXT_ICONS[f.ext] ?? "📁"}</span>
                      <span>{EXT_LABELS[f.ext] ?? f.ext.toUpperCase()}</span>
                    </a>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
