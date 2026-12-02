import { API_PREFIX, getSettings } from "./config";

/** Error envelope of the API: {"error": {"code", "message", "details"}}. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;

  constructor(status: number, code: string, message: string, details: unknown = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }

  /** Network-level failure (API unreachable, CORS, DNS…). */
  get isNetwork(): boolean {
    return this.status === 0;
  }

  /** Flatten `details` (list of strings, list of {field,message}, or {field}) into display lines. */
  get detailLines(): string[] {
    return flattenDetails(this.details);
  }
}

export function flattenDetails(details: unknown): string[] {
  if (details === null || details === undefined) return [];
  if (typeof details === "string") return [details];
  if (Array.isArray(details)) {
    return details.flatMap((d) => {
      if (typeof d === "string") return [d];
      if (d && typeof d === "object") {
        const o = d as Record<string, unknown>;
        if (typeof o.message === "string") {
          const where = o.field ?? o.line ?? o.row ?? o.loc;
          return [where !== undefined && where !== null ? `${String(where)}: ${o.message}` : o.message];
        }
        return [JSON.stringify(o)];
      }
      return [String(d)];
    });
  }
  if (typeof details === "object") {
    const o = details as Record<string, unknown>;
    if (typeof o.message === "string") return [o.message];
    return Object.entries(o).map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`);
  }
  return [String(details)];
}

/** Field → message map from server validation details (when the server names fields). */
export function fieldErrors(error: unknown): Record<string, string> {
  const out: Record<string, string> = {};
  if (!(error instanceof ApiError)) return out;
  const d = error.details;
  if (Array.isArray(d)) {
    for (const item of d) {
      if (item && typeof item === "object" && typeof (item as { field?: unknown }).field === "string") {
        out[(item as { field: string }).field] = String((item as { message?: unknown }).message ?? error.message);
      }
    }
  } else if (d && typeof d === "object" && typeof (d as { field?: unknown }).field === "string") {
    out[(d as { field: string }).field] = error.message;
  }
  return out;
}

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return String(error);
}

export type QueryValue = string | number | boolean | null | undefined;

export interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  query?: Record<string, QueryValue>;
  /** JSON body (serialised) or FormData (sent as multipart). */
  body?: unknown;
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

export function apiUrl(path: string, query?: Record<string, QueryValue>): string {
  const { apiUrl: base } = getSettings();
  const url = new URL(`${base}${API_PREFIX}${path}`);
  if (query) {
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
    }
  }
  return url.toString();
}

/** Authentication headers derived from the Settings page (API key and/or acting user). */
export function authHeaders(): Record<string, string> {
  const { apiKey, actingUser } = getSettings();
  const h: Record<string, string> = {};
  if (apiKey) h["X-API-Key"] = apiKey;
  if (actingUser) h["X-EvalBench-User"] = actingUser;
  return h;
}

async function toApiError(res: Response): Promise<ApiError> {
  let code = `http_${res.status}`;
  let message = res.statusText || `Request failed with status ${res.status}`;
  let details: unknown = null;
  try {
    const text = await res.text();
    if (text) {
      try {
        const data = JSON.parse(text) as { error?: { code?: string; message?: string; details?: unknown }; detail?: unknown };
        if (data.error) {
          code = data.error.code ?? code;
          message = data.error.message ?? message;
          details = data.error.details ?? null;
        } else if (data.detail) {
          message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        }
      } catch {
        message = text.slice(0, 500);
      }
    }
  } catch {
    /* body unreadable */
  }
  return new ApiError(res.status, code, message, details);
}

/** Low-level request returning the raw Response (used for downloads and streams). Throws ApiError. */
export async function apiRaw(path: string, opts: RequestOptions = {}): Promise<Response> {
  const headers: Record<string, string> = { Accept: "application/json", ...authHeaders(), ...opts.headers };
  let body: BodyInit | undefined;
  if (opts.body instanceof FormData) {
    body = opts.body;
  } else if (opts.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.body);
  }
  let res: Response;
  try {
    res = await fetch(apiUrl(path, opts.query), { method: opts.method ?? "GET", headers, body, signal: opts.signal, cache: "no-store" });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    const { apiUrl: base } = getSettings();
    throw new ApiError(0, "network_error", `Cannot reach the EvalBench API at ${base}. Check that it is running, that the URL in Settings is correct, and that this origin is allowed by its CORS configuration.`);
  }
  if (!res.ok) throw await toApiError(res);
  return res;
}

/** JSON request. Returns `undefined` for 204 responses. */
export async function api<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const res = await apiRaw(path, opts);
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  return (text ? JSON.parse(text) : undefined) as T;
}
