const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Position = "QB" | "RB" | "WR" | "TE";
export type ScoringFormat = "half_ppr" | "standard" | "full_ppr";

export interface PlayerRanking {
  rank: number;
  player_id: string;
  player_name: string;
  team: string;
  projected_points: number;
}

export interface RankingsResponse {
  position: Position;
  season: number;
  week: number;
  scoring_format: ScoringFormat;
  model: string;
  rankings: PlayerRanking[];
}

export interface HealthResponse {
  status: string;
  version: string;
}

export interface MetricsResponse {
  results: Record<string, unknown>[];
  source: string;
}

export interface PlayerProjection {
  player_id: string;
  player_name: string;
  position: Position;
  team: string;
  opponent: string;
  season: number;
  week: number;
  projected_points: number;
  floor: number;
  ceiling: number;
  std: number;
  scoring_format: ScoringFormat;
}

export interface PlayersResponse {
  players: PlayerProjection[];
  total: number;
  page: number;
  page_size: number;
  season: number;
  week: number;
}

async function fetchJson<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API error ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetchJson<HealthResponse>("/health"),
  metrics: () => fetchJson<MetricsResponse>("/metrics"),

  rankings: (position: Position, season: number, week: number, format: ScoringFormat = "half_ppr") =>
    fetchJson<RankingsResponse>("/rankings", {
      method: "POST",
      body: JSON.stringify({ position, season, week, scoring_format: format, top_n: 32 }),
    }),

  projections: (params: {
    position?: Position;
    season?: number;
    week?: number;
    format?: ScoringFormat;
    page?: number;
    page_size?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.position) qs.set("position", params.position);
    if (params.season) qs.set("season", String(params.season));
    if (params.week) qs.set("week", String(params.week));
    if (params.format) qs.set("scoring_format", params.format);
    if (params.page) qs.set("page", String(params.page));
    if (params.page_size) qs.set("page_size", String(params.page_size));
    return fetchJson<PlayersResponse>(`/projections?${qs}`);
  },

  player: (id: string, season?: number) => {
    const qs = season ? `?season=${season}` : "";
    return fetchJson<Record<string, unknown>>(`/players/${id}${qs}`);
  },

  predictability: (params: { position?: Position; stat_col?: string }) => {
    const qs = new URLSearchParams();
    if (params.position) qs.set("position", params.position);
    if (params.stat_col) qs.set("stat_col", params.stat_col);
    return fetchJson<Record<string, unknown>[]>(`/predictability?${qs}`);
  },
};
