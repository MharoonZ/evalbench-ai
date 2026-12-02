import { z } from "zod";

/**
 * Numeric form fields are kept as strings in React Hook Form (an empty input is "", never NaN) and
 * validated with these helpers; convert with `toNumber` / `toNullableNumber` when building the payload.
 */
export function numberField(opts: { min?: number; max?: number; gt?: number; int?: boolean; required?: boolean; label?: string } = {}) {
  const what = opts.label ?? "Value";
  return z
    .string()
    .trim()
    .superRefine((raw, ctx) => {
      if (raw === "") {
        if (opts.required) ctx.addIssue({ code: "custom", message: `${what} is required` });
        return;
      }
      const n = Number(raw);
      if (!Number.isFinite(n)) return void ctx.addIssue({ code: "custom", message: `${what} must be a number` });
      if (opts.int && !Number.isInteger(n)) return void ctx.addIssue({ code: "custom", message: `${what} must be a whole number` });
      if (opts.min !== undefined && n < opts.min) return void ctx.addIssue({ code: "custom", message: `${what} must be at least ${opts.min}` });
      if (opts.gt !== undefined && n <= opts.gt) return void ctx.addIssue({ code: "custom", message: `${what} must be greater than ${opts.gt}` });
      if (opts.max !== undefined && n > opts.max) return void ctx.addIssue({ code: "custom", message: `${what} must be at most ${opts.max}` });
    });
}

export function toNullableNumber(raw: string | undefined | null): number | null {
  if (raw === undefined || raw === null || raw.trim() === "") return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

export function toNumber(raw: string, fallback: number): number {
  return toNullableNumber(raw) ?? fallback;
}

export function fromNumber(n: number | null | undefined): string {
  return n === null || n === undefined ? "" : String(n);
}

/** Optional JSON object entered as text. "" → {} (or null when `nullable`). */
export function jsonObjectField(opts: { nullable?: boolean } = {}) {
  return z.string().superRefine((raw, ctx) => {
    if (raw.trim() === "") return;
    try {
      const v: unknown = JSON.parse(raw);
      if (v === null && opts.nullable) return;
      if (typeof v !== "object" || v === null || Array.isArray(v)) ctx.addIssue({ code: "custom", message: "Must be a JSON object, e.g. {\"key\": \"value\"}" });
    } catch (e) {
      ctx.addIssue({ code: "custom", message: `Invalid JSON: ${e instanceof Error ? e.message : "parse error"}` });
    }
  });
}

export function parseJsonObject(raw: string): Record<string, unknown> | null {
  if (raw.trim() === "") return null;
  try {
    const v: unknown = JSON.parse(raw);
    return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}
