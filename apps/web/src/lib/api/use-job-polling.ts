"use client";

import { useQuery, type QueryKey } from "@tanstack/react-query";

import { api, type ApiError } from "./client";
import { useHydrated } from "./config";

const TERMINAL = new Set(["COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"]);

/** Statuses shared by every asynchronous job table (JobMixin on the API). */
export function isTerminalJobStatus(status: string | null | undefined): boolean {
  return !!status && TERMINAL.has(status.toUpperCase());
}

/**
 * Poll an asynchronous job resource until it reaches a terminal status.
 *
 *   const job = useJobPolling<Benchmark>(["inference", "benchmark", id], `/inference/benchmarks/${id}`);
 *
 * Works for any resource exposing a `status` field (override `isTerminal` otherwise).
 */
export function useJobPolling<T extends { status?: string | null }>(
  key: QueryKey,
  path: string,
  opts: { enabled?: boolean; intervalMs?: number; isTerminal?: (data: T) => boolean } = {},
) {
  const hydrated = useHydrated();
  const done = opts.isTerminal ?? ((d: T) => isTerminalJobStatus(d.status));
  return useQuery<T, ApiError>({
    queryKey: key,
    queryFn: ({ signal }) => api<T>(path, { signal }),
    enabled: hydrated && (opts.enabled ?? true),
    refetchInterval: (q) => (q.state.data && done(q.state.data) ? false : (opts.intervalMs ?? 1500)),
  });
}
