"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";

import { api } from "./client";
import { qk } from "./hooks";
import { readEventStream } from "./sse";
import type { RunProgress } from "./types";

export type ProgressTransport = "idle" | "sse" | "polling";

/**
 * Live progress of a run. Uses the SSE stream (`GET /runs/{id}/events`) and falls back to polling
 * `GET /runs/{id}/progress` when streaming fails. When the run reaches a terminal state the run
 * queries are invalidated so summaries, samples and reports refresh.
 */
export function useRunProgress(runId: string, active: boolean): { progress: RunProgress | null; transport: ProgressTransport } {
  const qc = useQueryClient();
  const [progress, setProgress] = useState<RunProgress | null>(null);
  const [transport, setTransport] = useState<ProgressTransport>("idle");
  const finished = useRef(false);

  useEffect(() => {
    if (!runId || !active) return;
    finished.current = false;
    const controller = new AbortController();
    let timer: number | undefined;

    const finish = () => {
      if (finished.current) return;
      finished.current = true;
      void qc.invalidateQueries({ queryKey: ["runs"] });
      void qc.invalidateQueries({ queryKey: ["overview"] });
      void qc.invalidateQueries({ queryKey: ["reports"] });
    };

    const apply = (p: RunProgress) => {
      setProgress(p);
      if (p.terminal) finish();
    };

    const poll = async () => {
      if (controller.signal.aborted || finished.current) return;
      setTransport("polling");
      try {
        apply(await api<RunProgress>(`/runs/${runId}/progress`, { signal: controller.signal }));
      } catch {
        /* transient: keep polling */
      }
      if (!finished.current && !controller.signal.aborted) timer = window.setTimeout(poll, 1500);
    };

    readEventStream(
      `/runs/${runId}/events`,
      (msg) => {
        if (msg.event !== "progress" && msg.event !== "done") return;
        setTransport("sse");
        try {
          apply(JSON.parse(msg.data) as RunProgress);
        } catch {
          /* ignore malformed frame */
        }
      },
      controller.signal,
    )
      .then(() => {
        // stream closed without a terminal event (proxy timeout…): continue by polling
        if (!finished.current) void poll();
      })
      .catch(() => {
        if (!controller.signal.aborted) void poll();
      });

    return () => {
      controller.abort();
      if (timer) window.clearTimeout(timer);
    };
  }, [runId, active, qc]);

  return { progress: active || progress?.terminal ? progress : null, transport: active ? transport : "idle" };
}

export { qk };
