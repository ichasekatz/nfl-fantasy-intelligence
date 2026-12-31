"use client";

import { useQuery } from "@tanstack/react-query";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface CurrentSeason {
  season: number;
  week: number;
  is_playoffs: boolean;
  is_offseason: boolean;
  week_start: string;
  week_end: string;
}

const FALLBACK: CurrentSeason = {
  season: new Date().getFullYear(),
  week: 1,
  is_playoffs: false,
  is_offseason: true,
  week_start: "",
  week_end: "",
};

export function useCurrentSeason(): CurrentSeason {
  const { data } = useQuery<CurrentSeason>({
    queryKey: ["season/current"],
    queryFn: () => fetch(`${API_BASE}/season/current`).then((r) => r.json()),
    staleTime: 60 * 60 * 1000, // 1 hour
    retry: false,
  });
  return data ?? FALLBACK;
}
