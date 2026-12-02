"use client";

import { Check, ChevronLeft, ChevronRight, Copy } from "lucide-react";
import * as React from "react";

import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { formatDateTime, formatRelative } from "@/lib/format";
import { cn } from "@/lib/utils";

export function CopyButton({ value, label = "Copy", className }: { value: string; label?: string; className?: string }) {
  const [copied, setCopied] = React.useState(false);
  return (
    <Tooltip content={copied ? "Copied" : label}>
      <button
        type="button"
        aria-label={label}
        className={cn("inline-flex size-6 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-surface-2 hover:text-foreground", className)}
        onClick={async (e) => {
          e.stopPropagation();
          try {
            await navigator.clipboard.writeText(value);
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1500);
          } catch {
            /* clipboard unavailable (insecure context) */
          }
        }}
      >
        {copied ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
      </button>
    </Tooltip>
  );
}

/** Monospace identifier / hash, truncated in the middle of the UI but copyable in full. */
export function Mono({ value, truncate = 12, copy = true, className }: { value: string | null | undefined; truncate?: number | false; copy?: boolean; className?: string }) {
  if (!value) return <span className="text-subtle-foreground">n/a</span>;
  const shown = truncate && value.length > truncate ? `${value.slice(0, truncate)}…` : value;
  return (
    <span className={cn("inline-flex items-center gap-0.5 align-middle", className)}>
      <code className="font-mono text-xs text-foreground" title={value}>
        {shown}
      </code>
      {copy ? <CopyButton value={value} label="Copy full value" /> : null}
    </span>
  );
}

/** Relative time with the absolute timestamp in a tooltip. */
export function TimeAgo({ value, className }: { value: string | null | undefined; className?: string }) {
  const [now, setNow] = React.useState<Date | null>(null);
  React.useEffect(() => {
    setNow(new Date());
    const t = window.setInterval(() => setNow(new Date()), 30_000);
    return () => window.clearInterval(t);
  }, []);
  if (!value) return <span className="text-subtle-foreground">n/a</span>;
  return (
    <time dateTime={value} title={formatDateTime(value)} className={cn("whitespace-nowrap", className)}>
      {now ? formatRelative(value, now) : formatDateTime(value)}
    </time>
  );
}

/** Server-side pagination footer (limit/offset). */
export function Pagination({ total, limit, offset, onChange, className, noun = "rows" }: { total: number; limit: number; offset: number; onChange: (offset: number) => void; className?: string; noun?: string }) {
  const from = total === 0 ? 0 : offset + 1;
  const to = Math.min(total, offset + limit);
  const page = Math.floor(offset / limit) + 1;
  const pages = Math.max(1, Math.ceil(total / limit));
  return (
    <div className={cn("flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs text-muted-foreground", className)}>
      <span className="tabular" aria-live="polite">
        {from.toLocaleString("en-US")}–{to.toLocaleString("en-US")} of {total.toLocaleString("en-US")} {noun}
      </span>
      <div className="flex items-center gap-1">
        <Button variant="secondary" size="icon-sm" aria-label="Previous page" disabled={offset <= 0} onClick={() => onChange(Math.max(0, offset - limit))}>
          <ChevronLeft />
        </Button>
        <span className="px-1.5 tabular">
          Page {page} of {pages}
        </span>
        <Button variant="secondary" size="icon-sm" aria-label="Next page" disabled={offset + limit >= total} onClick={() => onChange(offset + limit)}>
          <ChevronRight />
        </Button>
      </div>
    </div>
  );
}

/** Definition list used for compact key/value facts. */
export function KeyValue({ items, className, columns = 2 }: { items: { label: React.ReactNode; value: React.ReactNode }[]; className?: string; columns?: 1 | 2 | 3 | 4 }) {
  const cols = { 1: "", 2: "sm:grid-cols-2", 3: "sm:grid-cols-2 lg:grid-cols-3", 4: "sm:grid-cols-2 lg:grid-cols-4" }[columns];
  return (
    <dl className={cn("grid gap-x-6 gap-y-3", cols, className)}>
      {items.map((it, i) => (
        <div key={i} className="min-w-0">
          <dt className="text-2xs font-medium tracking-wide text-subtle-foreground uppercase">{it.label}</dt>
          <dd className="mt-0.5 min-w-0 text-sm break-words">{it.value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Preformatted text block (prompts, outputs) that preserves whitespace and wraps long lines. */
export function TextBlock({ children, className, empty = "empty", mono = true, maxHeight = true }: { children: string | null | undefined; className?: string; empty?: string; mono?: boolean; maxHeight?: boolean }) {
  if (children === null || children === undefined || children === "") {
    return <p className={cn("rounded-md border border-dashed border-border px-3 py-2 text-xs text-subtle-foreground italic", className)}>({empty})</p>;
  }
  return (
    <pre tabIndex={0} className={cn("scrollbar-thin overflow-auto rounded-md border border-border bg-surface-2/50 px-3 py-2 text-[13px] leading-relaxed break-words whitespace-pre-wrap", mono ? "font-mono" : "font-sans", maxHeight && "max-h-96", className)}>
      {children}
    </pre>
  );
}

/** Small "label: value" stat tile. */
export function StatTile({ label, value, sub, className, badge }: { label: string; value: React.ReactNode; sub?: React.ReactNode; className?: string; badge?: React.ReactNode }) {
  return (
    <div className={cn("rounded-lg border border-border bg-surface px-4 py-3 shadow-card", className)}>
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs font-medium text-muted-foreground">{label}</p>
        {badge}
      </div>
      <div className="mt-1 text-2xl font-semibold tracking-tight">{value}</div>
      {sub ? <div className="mt-1 text-xs text-muted-foreground">{sub}</div> : null}
    </div>
  );
}
