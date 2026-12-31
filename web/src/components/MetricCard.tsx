interface MetricCardProps {
  label: string;
  value: string | number;
  sub?: string;
  trend?: "up" | "down" | "neutral";
  highlight?: boolean;
}

export default function MetricCard({ label, value, sub, trend, highlight }: MetricCardProps) {
  const trendColor = trend === "up" ? "var(--good)" : trend === "down" ? "var(--bad)" : "var(--text-muted)";
  const trendIcon = trend === "up" ? "↑" : trend === "down" ? "↓" : "";

  return (
    <div className="metric-card" style={highlight ? { borderColor: "var(--accent-teal)" } : {}}>
      <div style={{ color: "var(--text-muted)", fontSize: 11, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 6 }}>
        {label}
      </div>
      <div style={{ fontSize: 24, fontWeight: 700, color: "var(--text-primary)", lineHeight: 1 }}>
        {value}
        {trendIcon && (
          <span style={{ fontSize: 14, marginLeft: 4, color: trendColor }}>{trendIcon}</span>
        )}
      </div>
      {sub && (
        <div style={{ marginTop: 4, fontSize: 12, color: "var(--text-muted)" }}>{sub}</div>
      )}
    </div>
  );
}
