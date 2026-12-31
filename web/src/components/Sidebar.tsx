"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV_SECTIONS = [
  {
    label: "Overview",
    items: [
      { href: "/", label: "Home Dashboard", icon: "🏠" },
      { href: "/projections", label: "Weekly Projections", icon: "📊" },
      { href: "/projections/game-context", label: "Game Context", icon: "🌤️" },
      { href: "/projections/adjusted", label: "Adjusted Projection", icon: "🎯" },
    ],
  },
  {
    label: "Players",
    items: [
      { href: "/players", label: "Player Explorer", icon: "🏈" },
      { href: "/matchups", label: "Matchup Explorer", icon: "⚔️" },
      { href: "/stat-explorer", label: "Stat Explorer", icon: "🔎" },
    ],
  },
  {
    label: "Predictions",
    items: [
      { href: "/distributions", label: "Stat Distributions", icon: "📈" },
      { href: "/predictability", label: "Predictability Lab", icon: "🎯" },
      { href: "/predictability/heatmap", label: "Context Heatmap", icon: "🌡️" },
      { href: "/predictability/forecastability", label: "Stat Rankings", icon: "📉" },
      { href: "/predictability/confidence", label: "Signal Confidence", icon: "🎯" },
      { href: "/leaderboard", label: "Skill Leaderboard", icon: "🏆" },
      { href: "/threshold", label: "Threshold Calculator", icon: "🎲" },
      { href: "/history", label: "Prediction History", icon: "📜" },
    ],
  },
  {
    label: "Simulation",
    items: [
      { href: "/simulator", label: "Game Simulator", icon: "🎰" },
      { href: "/correlated", label: "Correlated Events", icon: "🔗" },
      { href: "/what-if", label: "What-If Analysis", icon: "🔀" },
    ],
  },
  {
    label: "Market Research",
    items: [
      { href: "/markets", label: "Market Monitor", icon: "📡" },
      { href: "/markets/compare", label: "Model vs Market", icon: "🏦" },
      { href: "/markets/history", label: "Historical Markets", icon: "📋" },
      { href: "/markets/polymarket", label: "Polymarket Monitor", icon: "🌐" },
      { href: "/markets/cross", label: "Cross-Market Compare", icon: "⚖️" },
      { href: "/markets/backtest", label: "Market Backtest", icon: "🔙" },
      { href: "/markets/accuracy", label: "Accuracy Lab", icon: "🎯" },
      { href: "/markets/data-quality", label: "Market Data Quality", icon: "🏥" },
      { href: "/markets/movement", label: "Market Movement", icon: "📊" },
      { href: "/paper-trading", label: "Paper Trading", icon: "💹" },
    ],
  },
  {
    label: "Research",
    items: [
      { href: "/model-performance", label: "Model Performance", icon: "🔬" },
      { href: "/calibration", label: "Calibration Lab", icon: "📐" },
      { href: "/reports", label: "Reports", icon: "📑" },
      { href: "/reports/weekly-summary", label: "Weekly Summary", icon: "📋" },
      { href: "/optimizer", label: "DFS Optimizer", icon: "🏆" },
      { href: "/historical", label: "Historical Data", icon: "🗄️" },
      { href: "/experiments", label: "Experiments", icon: "🧪" },
    ],
  },
  {
    label: "Admin",
    items: [
      { href: "/data-quality", label: "Data Quality", icon: "✅" },
    ],
  },
];

export default function Sidebar() {
  const pathname = usePathname();

  return (
    <aside
      className="flex flex-col w-56 min-w-56 h-screen overflow-y-auto border-r"
      style={{
        background: "var(--bg-secondary)",
        borderColor: "var(--border)",
      }}
    >
      {/* Logo */}
      <div className="px-4 py-5 border-b" style={{ borderColor: "var(--border)" }}>
        <div className="flex items-center gap-2">
          <span className="text-xl">🏈</span>
          <div>
            <div className="font-bold text-sm" style={{ color: "var(--text-primary)" }}>
              NFL Intelligence
            </div>
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>
              Fantasy Analytics
            </div>
          </div>
        </div>
      </div>

      {/* Nav sections */}
      <nav className="flex-1 py-2 px-2">
        {NAV_SECTIONS.map((section) => (
          <div key={section.label} className="mb-1">
            <div className="section-header">{section.label}</div>
            {section.items.map((item) => {
              const isActive = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`sidebar-link ${isActive ? "active" : ""}`}
                >
                  <span>{item.icon}</span>
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </div>
        ))}
      </nav>

      {/* Footer */}
      <div className="px-4 py-3 border-t text-xs" style={{ borderColor: "var(--border)", color: "var(--text-muted)" }}>
        NFL 2026 Season
      </div>
    </aside>
  );
}
