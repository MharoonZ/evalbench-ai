import { apiRaw } from "./client";

export interface SseMessage {
  event: string;
  data: string;
}

/**
 * Minimal Server-Sent Events reader on top of fetch(). The native EventSource cannot send the
 * X-API-Key / X-EvalBench-User headers, so the stream is parsed manually.
 * Resolves when the server closes the stream; rejects on network / HTTP errors or abort.
 */
export async function readEventStream(path: string, onMessage: (msg: SseMessage) => void, signal: AbortSignal): Promise<void> {
  const res = await apiRaw(path, { headers: { Accept: "text/event-stream" }, signal });
  if (!res.body) throw new Error("streaming responses are not supported by this browser");
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let sep = buffer.indexOf("\n\n");
    while (sep !== -1) {
      const chunk = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const msg = parseSseChunk(chunk);
      if (msg) onMessage(msg);
      sep = buffer.indexOf("\n\n");
    }
  }
}

export function parseSseChunk(chunk: string): SseMessage | null {
  let event = "message";
  const data: string[] = [];
  for (const line of chunk.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    const idx = line.indexOf(":");
    const field = idx === -1 ? line : line.slice(0, idx);
    const value = idx === -1 ? "" : line.slice(idx + 1).replace(/^ /, "");
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  return data.length ? { event, data: data.join("\n") } : null;
}
