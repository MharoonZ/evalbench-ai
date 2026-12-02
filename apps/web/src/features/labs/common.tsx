"use client";

import { Ban, Loader } from "lucide-react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import * as React from "react";

import { JsonViewer } from "@/components/shared/json-viewer";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Progress } from "@/components/ui/progress";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError, errorMessage } from "@/lib/api/client";
import { isActiveStatus } from "@/lib/api/hooks";
import type { ModelConfig } from "@/lib/api/types";
import { formatDuration } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Building blocks shared by the six laboratory features. */

/** Card with a title row; the unit every lab detail page is composed of. */
export function Section({ title, description, badges, actions, children, className, contentClassName, testId }: { title: string; description?: React.ReactNode; badges?: React.ReactNode; actions?: React.ReactNode; children: React.ReactNode; className?: string; contentClassName?: string; testId?: string }) {
  return (
    <Card className={className} data-testid={testId}>
      <CardHeader>
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle>{title}</CardTitle>
            {badges}
          </div>
          {description ? <CardDescription>{description}</CardDescription> : null}
        </div>
        {actions ? <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div> : null}
      </CardHeader>
      <CardContent className={cn("space-y-3", contentClassName)}>{children}</CardContent>
    </Card>
  );
}

/** Compact static table for small result sets inside a Section (no sorting / paging). */
export function MiniTable({ head, rows, align, caption, className, empty = "Nothing to show.", maxHeight }: { head: React.ReactNode[]; rows: React.ReactNode[][]; align?: ("left" | "right" | "center")[]; caption: string; className?: string; empty?: string; maxHeight?: boolean }) {
  if (rows.length === 0) return <p className="rounded-md border border-dashed border-border px-3 py-2 text-xs text-subtle-foreground">{empty}</p>;
  const cls = (i: number) => (align?.[i] === "right" ? "text-right" : align?.[i] === "center" ? "text-center" : "text-left");
  return (
    <div className={cn("scrollbar-thin overflow-auto rounded-md border border-border", maxHeight && "max-h-96", className)}>
      <table className="w-full border-collapse text-xs">
        <caption className="sr-only">{caption}</caption>
        <thead className="sticky top-0 z-[1]">
          <tr className="border-b border-border bg-surface-2">
            {head.map((h, i) => (
              <th key={i} scope="col" className={cn("px-2.5 py-1.5 text-2xs font-semibold tracking-wide whitespace-nowrap text-muted-foreground uppercase", cls(i))}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, ri) => (
            <tr key={ri} className="border-b border-border last:border-0">
              {r.map((c, ci) => (
                <td key={ci} className={cn("px-2.5 py-1.5 align-top", cls(ci))}>
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** "n/a" that always states why (visible text, not only a tooltip). */
export function NaReason({ reason, className }: { reason?: string | null; className?: string }) {
  return (
    <span data-na className={cn("text-xs text-subtle-foreground", className)}>
      n/a{reason ? <span className="font-sans"> — {reason}</span> : null}
    </span>
  );
}

/** Plain-language caveats delivered by the API (`notes`, `warnings`). */
export function NotesList({ notes, title = "Notes from the API", tone = "neutral", className }: { notes: (string | null | undefined)[] | null | undefined; title?: string; tone?: "neutral" | "warning" | "info"; className?: string }) {
  const list = (notes ?? []).filter((n): n is string => !!n);
  if (list.length === 0) return null;
  return (
    <Alert tone={tone} title={title} className={className}>
      <ul className="list-disc space-y-0.5 pl-4">
        {list.map((n, i) => (
          <li key={i}>{n}</li>
        ))}
      </ul>
    </Alert>
  );
}

/** A 503 "unavailable" (capability missing in this deployment) shown verbatim; other errors as danger. */
export function MutationError({ error, className }: { error: unknown; className?: string }) {
  if (!error) return null;
  const api = error instanceof ApiError ? error : null;
  const unavailable = api?.status === 503;
  return (
    <Alert tone={unavailable ? "warning" : "danger"} title={unavailable ? "Not available in this deployment" : "The API rejected the request"} className={className}>
      <p data-testid="server-error">{errorMessage(error)}</p>
      {api && api.detailLines.length ? (
        <ul className="mt-1 list-disc pl-4">
          {api.detailLines.slice(0, 8).map((l, i) => (
            <li key={i}>{l}</li>
          ))}
        </ul>
      ) : null}
    </Alert>
  );
}

/** Status line of a background job with progress, error and a cancel action that explains itself. */
export function JobBanner({
  status,
  error,
  done,
  total,
  stage,
  startedAt,
  finishedAt,
  onCancel,
  cancelling,
  cancelRequested,
  noun = "job",
  children,
}: {
  status: string;
  error?: string | null;
  done?: number | null;
  total?: number | null;
  stage?: string | null;
  startedAt?: string | null;
  finishedAt?: string | null;
  onCancel?: () => void;
  cancelling?: boolean;
  cancelRequested?: boolean;
  noun?: string;
  children?: React.ReactNode;
}) {
  const active = isActiveStatus(status);
  const pct = total ? ((done ?? 0) / total) * 100 : null;
  return (
    <div className="space-y-2" data-testid="job-banner" data-job-status={status}>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-lg border border-border bg-surface px-4 py-3 shadow-card">
        <StatusBadge status={status} />
        {stage ? <span className="text-xs text-muted-foreground">Stage: <span className="font-mono text-foreground">{stage}</span></span> : null}
        {total ? (
          <span className="font-mono text-xs tabular">
            {done ?? 0}/{total}
          </span>
        ) : null}
        {active && pct !== null ? <Progress value={pct} label={`Progress of the ${noun}`} className="w-48" /> : null}
        {active ? <span className="flex items-center gap-1.5 text-xs text-muted-foreground"><Loader className="size-3.5 animate-spin" aria-hidden /> polling the API…</span> : null}
        {!active && startedAt && finishedAt ? <span className="text-xs text-muted-foreground">Duration <span className="font-mono text-foreground">{formatDuration(startedAt, finishedAt)}</span></span> : null}
        {children}
        {onCancel ? (
          <span className="ml-auto">
            <Tooltip content={!active ? `Only a queued or running ${noun} can be cancelled.` : cancelRequested ? "Cancellation was already requested; the job stops at its next checkpoint." : null}>
              <span tabIndex={!active || cancelRequested ? 0 : undefined}>
                <Button variant="destructive-outline" size="sm" disabled={!active || cancelling || cancelRequested} onClick={onCancel} aria-label={`Cancel ${noun}`}>
                  <Ban /> {cancelRequested && active ? "Cancelling…" : "Cancel"}
                </Button>
              </span>
            </Tooltip>
          </span>
        ) : null}
      </div>
      {error ? (
        <Alert tone="danger" title={`The ${noun} reported an error`}>
          <span className="scrollbar-thin block max-h-40 overflow-auto font-mono text-xs break-words whitespace-pre-wrap" data-testid="job-error">{error}</span>
        </Alert>
      ) : null}
    </div>
  );
}

/** Reproducibility manifest (git commit, packages, hardware) as stored with the job. */
export function ManifestSection({ manifest, title = "Reproducibility manifest" }: { manifest: unknown; title?: string }) {
  if (!manifest || (typeof manifest === "object" && Object.keys(manifest as object).length === 0)) return null;
  return (
    <Section title={title} description="Recorded by the API when the job ran: code version, package versions, hardware and seeds.">
      <JsonViewer value={manifest} expandDepth={1} label={title} />
    </Section>
  );
}

/** Read / write one query-string parameter (tabs, selected ids) so views are deep-linkable. */
export function useQueryParam(name: string, fallback = ""): [string, (value: string | null) => void] {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const value = params.get(name) ?? fallback;
  const set = React.useCallback(
    (v: string | null) => {
      const next = new URLSearchParams(Array.from(params.entries()));
      if (v === null || v === "" || v === fallback) next.delete(name);
      else next.set(name, v);
      const qs = next.toString();
      router.replace(qs ? `${pathname}?${qs}` : pathname, { scroll: false });
    },
    [params, router, pathname, name, fallback],
  );
  return [value, set];
}

export function modelOptionLabel(m: ModelConfig): string {
  return `${m.name} · ${m.provider}/${m.model_id}${m.is_mock ? " (mock)" : ""}`;
}

/** Checkbox + label + optional description row for multi-select lists. */
export function CheckRow({ id, checked, onChange, label, description, disabled, badges }: { id: string; checked: boolean; onChange: (checked: boolean) => void; label: React.ReactNode; description?: React.ReactNode; disabled?: boolean; badges?: React.ReactNode }) {
  return (
    <div className="flex items-start gap-2.5">
      <Checkbox id={id} checked={checked} disabled={disabled} onCheckedChange={(c) => onChange(c === true)} className="mt-0.5" />
      <div className="min-w-0 flex-1">
        <label htmlFor={id} className={cn("flex flex-wrap items-center gap-2 text-sm", disabled && "text-muted-foreground")}>
          {label}
          {badges}
        </label>
        {description ? <p className="text-xs text-muted-foreground">{description}</p> : null}
      </div>
    </div>
  );
}

/** "[lo, hi]" for a confidence interval, or nothing when the API gave none. */
export function ciText(lo: number | null | undefined, hi: number | null | undefined, fmt: (v: number) => string): string {
  if (lo === null || lo === undefined || hi === null || hi === undefined) return "";
  return `[${fmt(lo)}, ${fmt(hi)}]`;
}

/** Toggle list helper for string sets kept in React state. */
export function toggleIn(list: string[], value: string, on: boolean): string[] {
  return on ? (list.includes(value) ? list : [...list, value]) : list.filter((v) => v !== value);
}
