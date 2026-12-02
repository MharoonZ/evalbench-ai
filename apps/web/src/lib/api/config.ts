"use client";

import { useSyncExternalStore } from "react";

/**
 * Client-side connection settings. Everything here lives in the browser's localStorage:
 * the dashboard is a pure API client and holds no server-side secrets.
 */
export interface ClientSettings {
  /** API origin without the /api/v1 suffix. */
  apiUrl: string;
  /** Sent as X-API-Key when set. Stored in localStorage (readable by any script on this origin). */
  apiKey: string;
  /** Sent as X-EvalBench-User. Only honoured by servers running with auth disabled. */
  actingUser: string;
  /** Selected project id. */
  projectId: string;
}

export const DEFAULT_API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");
export const API_PREFIX = "/api/v1";
const STORAGE_KEY = "evalbench.settings.v1";
const DEFAULTS: ClientSettings = { apiUrl: DEFAULT_API_URL, apiKey: "", actingUser: "", projectId: "" };

let cache: ClientSettings | null = null;
const listeners = new Set<() => void>();

function read(): ClientSettings {
  if (typeof window === "undefined") return DEFAULTS;
  if (cache) return cache;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? (JSON.parse(raw) as Partial<ClientSettings>) : {};
    cache = { ...DEFAULTS, ...parsed, apiUrl: (parsed.apiUrl || DEFAULT_API_URL).replace(/\/+$/, "") };
  } catch {
    cache = DEFAULTS;
  }
  return cache;
}

export function getSettings(): ClientSettings {
  return read();
}

export function updateSettings(patch: Partial<ClientSettings>): void {
  const next = { ...read(), ...patch };
  next.apiUrl = (next.apiUrl || DEFAULT_API_URL).replace(/\/+$/, "");
  cache = next;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    /* storage unavailable (private mode): keep in memory */
  }
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (e: StorageEvent) => {
    if (e.key === STORAGE_KEY) {
      cache = null;
      listener();
    }
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

/** Reactive access to the connection settings. Returns defaults during server rendering. */
export function useSettings(): ClientSettings {
  return useSyncExternalStore(subscribe, read, () => DEFAULTS);
}

/** True once the component runs in the browser (localStorage-backed values are real). */
export function useHydrated(): boolean {
  return useSyncExternalStore(
    () => () => {},
    () => true,
    () => false,
  );
}
