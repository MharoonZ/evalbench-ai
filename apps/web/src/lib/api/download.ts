import { apiRaw, type QueryValue } from "./client";

export interface DownloadResult {
  filename: string;
  size: number;
  contentType: string;
  /** Response headers readable by the browser (subject to the server's CORS expose list). */
  headers: Headers;
  /** The downloaded text, only when `readText` was requested. */
  text?: string;
}

/** Parse a Content-Disposition header (RFC 6266, incl. filename*=UTF-8''…). */
export function filenameFromContentDisposition(header: string | null): string | null {
  if (!header) return null;
  const star = /filename\*\s*=\s*(?:UTF-8|utf-8)''([^;]+)/.exec(header);
  if (star) {
    try {
      return decodeURIComponent(star[1].trim());
    } catch {
      /* fall through */
    }
  }
  const quoted = /filename\s*=\s*"((?:[^"\\]|\\.)*)"/.exec(header);
  if (quoted) return quoted[1].replace(/\\(.)/g, "$1");
  const bare = /filename\s*=\s*([^;]+)/.exec(header);
  return bare ? bare[1].trim() : null;
}

/**
 * Authenticated file download: fetches with the configured API key / acting user, honours the
 * server's Content-Disposition filename and hands the blob to the browser's download manager.
 * Throws ApiError (e.g. 503 "unavailable" for optional formats) so callers can show the reason.
 */
export async function downloadFile(
  path: string,
  opts: { query?: Record<string, QueryValue>; fallbackName?: string; readText?: boolean } = {},
): Promise<DownloadResult> {
  const res = await apiRaw(path, { query: opts.query, headers: { Accept: "*/*" } });
  const blob = await res.blob();
  const filename = filenameFromContentDisposition(res.headers.get("Content-Disposition")) ?? opts.fallbackName ?? "download";
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return {
    filename,
    size: blob.size,
    contentType: res.headers.get("Content-Type") ?? blob.type,
    headers: res.headers,
    text: opts.readText ? await blob.text() : undefined,
  };
}
