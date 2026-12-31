"use client";

import { useState } from "react";
import { useMutation } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type ConfidenceResult = {
  predicted_mean: number;
  predicted_sigma: number;
  confidence: number;
  should_abstain: boolean;
  sharpness: number;
  calibration_error: number;
  days_since_obs_penalty: number;
  role_stability: number;
  ensemble_agreement: number;
  interval_width: number;
  model_version: string;
  timestamp: string;
  note: string;
};

function ConfidenceGauge({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  const color = value >= 0.65 ? "var(--accent-teal)" : value >= 0.45 ? "var(--warn)" : "var(--bad)";
  return (
    <div style={{ textAlign: "center", padding: "12px 0" }}>
      <div style={{ fontSize: 48, fontWeight: 900, color }}>{pct}%</div>
      <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 4 }}>Confidence Score</div>
      <div
        style={{
          marginTop: 8,
          padding: "4px 12px",
          borderRadius: 20,
          display: "inline-block",
          fontSize: 12,
          fontWeight: 700,
          background: value < 0.35 ? "rgba(239,68,68,0.15)" : "rgba(20,184,166,0.15)",
          color: value < 0.35 ? "var(--bad)" : "var(--accent-teal)",
        }}
      >
        {value < 0.35 ? "ABSTAIN" : "SIGNAL VALID"}
      </div>
    </div>
  );
}

function ComponentBar({ label, value }: { label: string; value: number }) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  const color = value >= 0.6 ? "var(--accent-teal)" : value >= 0.4 ? "var(--warn)" : "var(--bad)";
  return (
    <div style={{ marginBottom: 10 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 3 }}>
        <span style={{ color: "var(--text-secondary)" }}>{label}</span>
        <span style={{ fontWeight: 600, color }}>{pct.toFixed(0)}%</span>
      </div>
      <div style={{ background: "var(--bg-tertiary)", borderRadius: 4, height: 6 }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color, borderRadius: 4, transition: "width 0.3s" }} />
      </div>
    </div>
  );
}

export default function ConfidencePage() {
  const [mean, setMean] = useState(72.0);
  const [sigma, setSigma] = useState(20.0);
  const [calError, setCalError] = useState(0.05);
  const [daysObs, setDaysObs] = useState(3);
  const [roleStd, setRoleStd] = useState(0.05);
  const [ensStd, setEnsStd] = useState(0.0);
  const [trainSigma, setTrainSigma] = useState(20.0);

  const mutation = useMutation<ConfidenceResult, Error>({
    mutationFn: () => {
      const params = new URLSearchParams({
        predicted_mean: String(mean),
        predicted_sigma: String(sigma),
        calibration_error: String(calError),
        days_since_obs: String(daysObs),
        role_share_std: String(roleStd),
        ensemble_std: String(ensStd),
        training_sigma_ref: String(trainSigma),
      });
      return fetch(`${API_BASE}/predictability/confidence?${params}`, { method: "POST" }).then(
        (r) => r.json()
      );
    },
  });

  const result = mutation.data;

  return (
    <div style={{ padding: "24px 32px" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 20, fontWeight: 700, margin: "0 0 4px" }}>
          Signal Confidence Assessor
        </h1>
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Composite forecast reliability score from multiple uncertainty sources.
          Abstain recommended when confidence &lt; 35%.
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
        {/* Inputs */}
        <div className="card" style={{ padding: 20 }}>
          <div style={{ fontWeight: 600, marginBottom: 16 }}>Forecast Inputs</div>

          {[
            { label: "Predicted Mean", val: mean, set: setMean, step: 1, min: 0 },
            { label: "Predicted Std Dev (σ)", val: sigma, set: setSigma, step: 0.5, min: 0.1 },
            { label: "Training Distribution σ", val: trainSigma, set: setTrainSigma, step: 0.5, min: 0.1 },
          ].map(({ label, val, set, step, min }) => (
            <div key={label} style={{ marginBottom: 14 }}>
              <div style={{ fontSize: 12, color: "var(--text-muted)", marginBottom: 4 }}>{label}</div>
              <input
                type="number"
                className="input-field"
                style={{ width: "100%" }}
                step={step}
                min={min}
                value={val}
                onChange={(e) => set(Number(e.target.value))}
              />
            </div>
          ))}

          <div style={{ fontWeight: 600, margin: "16px 0 12px", fontSize: 13 }}>Uncertainty Factors</div>

          {[
            { label: "Calibration Error (0–1)", val: calError, set: setCalError, step: 0.01, min: 0, max: 1 },
            { label: "Days Since Last Obs", val: daysObs, set: setDaysObs, step: 1, min: 0, max: 365 },
            { label: "Role Share Std (0–1)", val: roleStd, set: setRoleStd, step: 0.01, min: 0, max: 1 },
            { label: "Ensemble Disagreement (σ)", val: ensStd, set: setEnsStd, step: 0.5, min: 0 },
          ].map(({ label, val, set, step, min, max }) => (
            <div key={label} style={{ marginBottom: 14 }}>
              <div style={{ fontSize: 12, color: "var(--text-muted)", marginBottom: 4 }}>{label}</div>
              <input
                type="number"
                className="input-field"
                style={{ width: "100%" }}
                step={step}
                min={min}
                max={max}
                value={val}
                onChange={(e) => set(Number(e.target.value))}
              />
            </div>
          ))}

          <button
            className="chip active"
            style={{ width: "100%", marginTop: 8, padding: "10px 0", fontSize: 14, fontWeight: 700 }}
            onClick={() => mutation.mutate()}
            disabled={mutation.isPending}
          >
            {mutation.isPending ? "Assessing…" : "Assess Confidence"}
          </button>
        </div>

        {/* Result */}
        <div>
          {!result && !mutation.isPending && (
            <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 60 }}>
              <div style={{ fontSize: 32, marginBottom: 12 }}>🎯</div>
              <div>Configure inputs and click "Assess Confidence"</div>
            </div>
          )}

          {mutation.isError && (
            <div className="card" style={{ color: "var(--warn)", textAlign: "center", padding: 40 }}>
              Assessment failed — ensure the backend is running.
            </div>
          )}

          {result && (
            <>
              <div className="card" style={{ marginBottom: 16 }}>
                <ConfidenceGauge value={result.confidence} />
                <div style={{ marginTop: 12, fontSize: 12, color: "var(--text-muted)", textAlign: "center" }}>
                  80% interval: [{(result.predicted_mean - result.interval_width / 2).toFixed(1)},{" "}
                  {(result.predicted_mean + result.interval_width / 2).toFixed(1)}]
                </div>
              </div>

              <div className="card" style={{ padding: 20 }}>
                <div style={{ fontWeight: 600, marginBottom: 14, fontSize: 13 }}>Component Scores</div>
                <ComponentBar label="Sharpness" value={result.sharpness} />
                <ComponentBar label="Calibration" value={1 - result.calibration_error} />
                <ComponentBar label="Data Freshness" value={1 - result.days_since_obs_penalty} />
                <ComponentBar label="Role Stability" value={result.role_stability} />
                <ComponentBar label="Ensemble Agreement" value={result.ensemble_agreement} />
              </div>
            </>
          )}
        </div>
      </div>

      <div className="card" style={{ marginTop: 20, fontSize: 12, color: "var(--text-secondary)" }}>
        {result?.note ?? "Research only. No real-money trading."}
      </div>
    </div>
  );
}
