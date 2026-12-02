/** Formatting helpers. Every helper returns "n/a" for null/undefined/NaN — a missing value is never rendered as 0. */

export const NA = "n/a";

function missing(v: unknown): v is null | undefined {
  return v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v));
}

export function formatNumber(v: number | null | undefined, digits = 0): string {
  if (missing(v)) return NA;
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function formatCompact(v: number | null | undefined): string {
  if (missing(v)) return NA;
  if (Math.abs(v) < 10_000) return v.toLocaleString("en-US", { maximumFractionDigits: 1 });
  return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(v);
}

export function formatPercent(v: number | null | undefined, digits = 1): string {
  if (missing(v)) return NA;
  return `${(v * 100).toFixed(digits)}%`;
}

/** Metric scores (normalized 0..1 or raw). */
export function formatScore(v: number | null | undefined, digits = 3): string {
  if (missing(v)) return NA;
  return v.toFixed(digits);
}

export function formatSigned(v: number | null | undefined, digits = 3): string {
  if (missing(v)) return NA;
  const s = v.toFixed(digits);
  return v > 0 ? `+${s}` : s;
}

export function formatMs(v: number | null | undefined): string {
  if (missing(v)) return NA;
  if (v < 1) return `${v.toFixed(2)} ms`;
  if (v < 100) return `${v.toFixed(1)} ms`;
  if (v < 10_000) return `${Math.round(v).toLocaleString("en-US")} ms`;
  return `${(v / 1000).toFixed(1)} s`;
}

export function formatUsd(v: number | null | undefined): string {
  if (missing(v)) return NA;
  if (v === 0) return "$0";
  const abs = Math.abs(v);
  const digits = abs >= 100 ? 0 : abs >= 1 ? 2 : abs >= 0.01 ? 4 : 6;
  return `$${v.toFixed(digits)}`;
}

export function formatPValue(v: number | null | undefined): string {
  if (missing(v)) return NA;
  if (v < 0.001) return "< 0.001";
  return v.toFixed(3);
}

export function formatBytes(v: number | null | undefined): string {
  if (missing(v)) return NA;
  const units = ["B", "KB", "MB", "GB"];
  let n = v;
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i += 1;
  }
  return `${n.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

/** The API serialises naive UTC timestamps (no offset). Treat a missing offset as UTC. */
export function parseApiDate(v: string | null | undefined): Date | null {
  if (!v) return null;
  const hasZone = /([zZ]|[+-]\d{2}:?\d{2})$/.test(v);
  const d = new Date(hasZone ? v : `${v}Z`);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function formatDateTime(v: string | null | undefined): string {
  const d = parseApiDate(v);
  if (!d) return NA;
  return d.toLocaleString("en-GB", { year: "numeric", month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

export function formatDate(v: string | null | undefined): string {
  const d = parseApiDate(v);
  if (!d) return NA;
  return d.toLocaleDateString("en-GB", { year: "numeric", month: "short", day: "2-digit" });
}

export function formatRelative(v: string | null | undefined, now: Date = new Date()): string {
  const d = parseApiDate(v);
  if (!d) return NA;
  const s = Math.round((now.getTime() - d.getTime()) / 1000);
  if (s < 0) return formatDateTime(v);
  if (s < 10) return "just now";
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  if (s < 86400 * 30) return `${Math.floor(s / 86400)}d ago`;
  return formatDate(v);
}

export function formatDuration(start: string | null | undefined, end: string | null | undefined): string {
  const a = parseApiDate(start);
  const b = parseApiDate(end);
  if (!a || !b) return NA;
  return formatSeconds((b.getTime() - a.getTime()) / 1000);
}

export function formatSeconds(s: number | null | undefined): string {
  if (missing(s)) return NA;
  if (s < 1) return `${Math.round(s * 1000)} ms`;
  if (s < 60) return `${s.toFixed(1)} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${Math.round(s % 60)}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

export function shortId(id: string | null | undefined, n = 8): string {
  if (!id) return NA;
  return id.length > n ? id.slice(0, n) : id;
}

export function titleCase(s: string): string {
  return s.replace(/[_-]+/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

export function pluralize(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
}
