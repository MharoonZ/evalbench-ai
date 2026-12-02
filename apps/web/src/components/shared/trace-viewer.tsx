"use client";

import { Bot, ChevronDown, ChevronRight, CircleAlert, FileText, Gauge, RotateCw, Terminal, Wrench, Zap } from "lucide-react";
import * as React from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { TraceEvent } from "@/lib/api/types";
import { formatMs, parseApiDate } from "@/lib/format";
import { cn } from "@/lib/utils";

import { JsonViewer } from "./json-viewer";
import { EmptyState } from "./states";

const TYPE_ICON: Record<string, React.ComponentType<{ className?: string }>> = {
  prompt: FileText,
  model_call: Bot,
  llm_call: Bot,
  scorer: Gauge,
  judge: Gauge,
  tool_call: Wrench,
  tool_result: Terminal,
  command: Terminal,
  retry: RotateCw,
  error: CircleAlert,
};

function summarize(event: TraceEvent): string | null {
  const p = event.payload;
  if (!p || typeof p !== "object") return typeof p === "string" ? p.slice(0, 140) : null;
  const o = p as Record<string, unknown>;
  const bits: string[] = [];
  if (typeof o.status === "string") bits.push(o.status);
  if (typeof o.value === "number") bits.push(`value ${o.value.toFixed(3)}`);
  if (typeof o.attempt === "number") bits.push(`attempt ${o.attempt}`);
  if (typeof o.finish_reason === "string") bits.push(`finish: ${o.finish_reason}`);
  if (typeof o.input_tokens === "number" || typeof o.output_tokens === "number") {
    bits.push(`${o.tokens_estimated ? "≈" : ""}${o.input_tokens ?? "?"} → ${o.output_tokens ?? "?"} tokens${o.tokens_estimated ? " (estimated)" : ""}`);
  }
  if (typeof o.exit_code === "number") bits.push(`exit ${o.exit_code}`);
  if (typeof o.tool === "string") bits.push(o.tool);
  return bits.length ? bits.join(" · ") : null;
}

function EventRow({ event, t0, maxDuration, open, onToggle }: { event: TraceEvent; t0: number | null; maxDuration: number; open: boolean; onToggle: () => void }) {
  const Icon = event.error ? CircleAlert : (TYPE_ICON[event.type] ?? Zap);
  const ts = parseApiDate(event.timestamp ?? null);
  const offset = ts && t0 !== null ? ts.getTime() - t0 : null;
  const hasPayload = event.payload !== null && event.payload !== undefined && !(typeof event.payload === "object" && Object.keys(event.payload as object).length === 0);
  const expandable = hasPayload || !!event.error;
  const summary = summarize(event);
  const width = event.duration_ms && maxDuration > 0 ? Math.max(2, (event.duration_ms / maxDuration) * 100) : 0;
  const panelId = `trace-event-${event.seq}`;
  return (
    <li className="relative pl-9" data-trace-type={event.type}>
      <span className={cn("absolute top-1.5 left-0 flex size-6 items-center justify-center rounded-full border bg-surface", event.error ? "border-danger/50 text-danger" : "border-border text-muted-foreground")} aria-hidden>
        <Icon className="size-3.5" />
      </span>
      <div className={cn("rounded-md border bg-surface", event.error ? "border-danger/40" : "border-border")}>
        <button
          type="button"
          disabled={!expandable}
          aria-expanded={expandable ? open : undefined}
          aria-controls={expandable ? panelId : undefined}
          onClick={onToggle}
          className={cn("flex w-full flex-wrap items-center gap-x-2 gap-y-1 rounded-md px-2.5 py-1.5 text-left", expandable && "hover:bg-surface-2/70")}
        >
          {expandable ? open ? <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" aria-hidden /> : <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden /> : <span className="w-3.5" />}
          <span className="font-mono text-2xs text-subtle-foreground tabular">#{event.seq}</span>
          <Badge variant={event.error ? "danger" : "neutral"}>{event.type}</Badge>
          <span className="min-w-0 truncate font-mono text-xs font-medium">{event.name ?? "(unnamed)"}</span>
          {summary ? <span className="min-w-0 truncate text-xs text-muted-foreground">{summary}</span> : null}
          <span className="ml-auto flex shrink-0 items-center gap-3 font-mono text-2xs text-muted-foreground tabular">
            {offset !== null ? <span title="Offset from the first event">+{formatMs(offset)}</span> : null}
            <span title="Duration" className="w-16 text-right">
              {event.duration_ms !== null && event.duration_ms !== undefined ? formatMs(event.duration_ms) : "—"}
            </span>
          </span>
        </button>
        {width > 0 ? (
          <div className="mx-2.5 mb-1.5 h-1 rounded-full bg-surface-3" aria-hidden>
            <div className={cn("h-1 rounded-full", event.error ? "bg-danger-solid" : "bg-[var(--series-1)]")} style={{ width: `${width}%` }} />
          </div>
        ) : null}
        {open && expandable ? (
          <div id={panelId} className="space-y-2 border-t border-border px-2.5 py-2">
            {event.timestamp ? (
              <p className="font-mono text-2xs text-subtle-foreground">
                started <time dateTime={event.timestamp}>{event.timestamp}</time>
                {event.duration_ms !== null && event.duration_ms !== undefined ? ` · took ${formatMs(event.duration_ms)}` : ""}
              </p>
            ) : null}
            {event.error ? (
              <p role="alert" className="rounded-md bg-danger-soft px-2.5 py-1.5 font-mono text-xs break-words whitespace-pre-wrap text-danger">
                {event.error}
              </p>
            ) : null}
            {hasPayload ? <JsonViewer value={event.payload} expandDepth={2} label={`Payload of event ${event.seq}`} /> : null}
          </div>
        ) : null}
      </div>
    </li>
  );
}

/**
 * Execution trace as a timeline. Each event is `{seq, type, name, timestamp, duration_ms, payload, error}`;
 * the same component renders evaluation traces (prompt → model_call → scorer…) and agent tool-call traces.
 * Events with errors are highlighted and start expanded.
 */
export function TraceViewer({ events, className, emptyLabel = "No trace events were recorded for this item." }: { events: TraceEvent[] | null | undefined; className?: string; emptyLabel?: string }) {
  const sorted = React.useMemo(() => [...(events ?? [])].sort((a, b) => a.seq - b.seq), [events]);
  const types = React.useMemo(() => Array.from(new Set(sorted.map((e) => e.type))), [sorted]);
  const [filter, setFilter] = React.useState<string | null>(null);
  const [open, setOpen] = React.useState<Set<number>>(() => new Set(sorted.filter((e) => e.error).map((e) => e.seq)));

  if (sorted.length === 0) return <EmptyState compact title={emptyLabel} className={className} />;

  const first = parseApiDate(sorted[0].timestamp ?? null);
  const t0 = first ? first.getTime() : null;
  const maxDuration = Math.max(0, ...sorted.map((e) => e.duration_ms ?? 0));
  const total = sorted.reduce((n, e) => n + (e.duration_ms ?? 0), 0);
  const errors = sorted.filter((e) => e.error).length;
  const visible = filter ? sorted.filter((e) => e.type === filter) : sorted;
  const toggle = (seq: number) =>
    setOpen((s) => {
      const n = new Set(s);
      if (n.has(seq)) n.delete(seq);
      else n.add(seq);
      return n;
    });

  return (
    <div className={cn("space-y-3", className)} data-testid="trace-viewer">
      <div className="flex flex-wrap items-center gap-2">
        <p className="text-xs text-muted-foreground">
          {sorted.length} {sorted.length === 1 ? "event" : "events"} · {formatMs(total)} recorded
          {errors ? <span className="text-danger"> · {errors} with errors</span> : null}
        </p>
        <div className="ml-auto flex flex-wrap items-center gap-1" role="group" aria-label="Filter events by type">
          <Button size="sm" variant={filter === null ? "secondary" : "ghost"} aria-pressed={filter === null} onClick={() => setFilter(null)}>
            All
          </Button>
          {types.map((t) => (
            <Button key={t} size="sm" variant={filter === t ? "secondary" : "ghost"} aria-pressed={filter === t} onClick={() => setFilter(t)}>
              {t}
            </Button>
          ))}
          <span className="mx-1 h-4 w-px bg-border" aria-hidden />
          <Button size="sm" variant="ghost" onClick={() => setOpen(new Set(sorted.map((e) => e.seq)))}>
            Expand all
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setOpen(new Set())}>
            Collapse all
          </Button>
        </div>
      </div>
      <ol className="relative space-y-2 before:absolute before:top-2 before:bottom-2 before:left-[11px] before:w-px before:bg-border">
        {visible.map((e) => (
          <EventRow key={e.seq} event={e} t0={t0} maxDuration={maxDuration} open={open.has(e.seq)} onToggle={() => toggle(e.seq)} />
        ))}
      </ol>
    </div>
  );
}
