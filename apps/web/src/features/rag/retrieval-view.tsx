"use client";

import { CircleCheck, CircleHelp, CircleX, FileText } from "lucide-react";
import * as React from "react";

import { Mono, TextBlock } from "@/components/shared/misc";
import { EmptyState } from "@/components/shared/states";
import { Badge } from "@/components/ui/badge";
import type { RagCitation, RagRetrieval } from "@/lib/api/labs/rag";

function fmtScore(k: string, v: number | null): string {
  if (v === null || v === undefined) return "n/a";
  return k.endsWith("_rank") ? `#${v}` : Math.abs(v) >= 100 ? v.toFixed(1) : v.toPrecision(3);
}

/**
 * Ranked retrieval visualisation: one row per retrieved chunk with its fused score, the score and rank of
 * every retriever that contributed, whether it is labelled relevant, and whether it made it into the context.
 */
export function RetrievalList({ items, citations }: { items: RagRetrieval[]; citations?: RagCitation[] }) {
  if (items.length === 0) return <EmptyState compact title="Nothing was retrieved for this question" />;
  const top = Math.max(1e-12, ...items.map((r) => r.score ?? 0));
  const citedKeys = new Set((citations ?? []).filter((c) => c.valid).map((c) => c.chunk_id));
  return (
    <ol className="space-y-2" data-testid="retrieval-list">
      {items.map((r) => {
        const cited = citedKeys.has(r.chunk_key) || (r.chunk_id !== null && citedKeys.has(r.chunk_id));
        return (
          <li key={`${r.rank}-${r.chunk_key}`} data-relevant={String(r.is_relevant)} data-in-context={r.in_context} className="rounded-md border border-border bg-surface p-3">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
              <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-surface-2 font-mono text-xs font-semibold tabular">{r.rank}</span>
              <span className="flex items-center gap-1 font-mono text-xs font-medium">
                <FileText className="size-3.5 text-muted-foreground" aria-hidden /> {r.doc_key}
              </span>
              {r.is_relevant === true ? (
                <Badge variant="success"><CircleCheck aria-hidden /> relevant</Badge>
              ) : r.is_relevant === false ? (
                <Badge variant="neutral"><CircleX aria-hidden /> not relevant</Badge>
              ) : (
                <Badge variant="outline" title="No relevance label exists for this question, so relevance cannot be judged."><CircleHelp aria-hidden /> unlabelled</Badge>
              )}
              {r.in_context ? <Badge variant="info">in context</Badge> : <Badge variant="warning">dropped from context</Badge>}
              {cited ? <Badge variant="accent">cited in answer</Badge> : null}
              <span className="ml-auto flex items-center gap-2">
                <span className="text-2xs text-subtle-foreground">{r.retriever} score</span>
                <span className="relative h-2 w-24 rounded-r-[4px] bg-surface-2" aria-hidden>
                  <span className="absolute inset-y-0 left-0 rounded-r-[4px] bg-[var(--series-1)]" style={{ width: `${Math.max(2, ((r.score ?? 0) / top) * 100)}%` }} />
                </span>
                <span className="w-14 text-right font-mono text-xs tabular">{fmtScore("score", r.score)}</span>
              </span>
            </div>
            <dl className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
              {Object.entries(r.scores ?? {}).map(([k, v]) => (
                <div key={k} className="flex items-baseline gap-1">
                  <dt className="text-subtle-foreground">{k.replace(/_/g, " ")}</dt>
                  <dd className="font-mono tabular">{fmtScore(k, v)}</dd>
                </div>
              ))}
              <div className="flex items-baseline gap-1">
                <dt className="text-subtle-foreground">chunk</dt>
                <dd><Mono value={r.chunk_key} truncate={36} /></dd>
              </div>
              {r.start_char !== undefined && r.end_char !== undefined ? (
                <div className="flex items-baseline gap-1">
                  <dt className="text-subtle-foreground">offsets</dt>
                  <dd className="font-mono tabular">{r.start_char}–{r.end_char}</dd>
                </div>
              ) : null}
            </dl>
            <TextBlock mono={false} className="mt-2 max-h-28 text-xs" empty="no text preview">{r.text ?? r.text_preview}</TextBlock>
          </li>
        );
      })}
    </ol>
  );
}

export function CitationList({ citations }: { citations: RagCitation[] }) {
  if (citations.length === 0) return <p className="text-xs text-muted-foreground">The answer contains no citations.</p>;
  return (
    <ul className="flex flex-wrap gap-1.5" data-testid="citations">
      {citations.map((c, i) => (
        <li key={i}>
          <Badge variant={c.valid ? "success" : "danger"} title={c.valid ? "The marker points to a chunk that was in the context." : "The marker does not point to a chunk in the context."}>
            [{c.marker}] {c.valid ? `→ ${c.doc_key ?? "chunk"}` : "invalid citation"}
          </Badge>
        </li>
      ))}
    </ul>
  );
}
