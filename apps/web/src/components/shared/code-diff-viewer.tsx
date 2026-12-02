"use client";

import { ChevronDown, ChevronRight, FileCode } from "lucide-react";
import * as React from "react";

import { cn } from "@/lib/utils";

import { parseUnifiedDiff, type DiffFile } from "@/lib/diff";

import { EmptyState } from "./states";

export { parseUnifiedDiff };

function FileBlock({ file, defaultOpen }: { file: DiffFile; defaultOpen: boolean }) {
  const [open, setOpen] = React.useState(defaultOpen);
  const path = file.newPath ?? file.oldPath ?? "(unknown file)";
  const state = file.oldPath === null ? "added" : file.newPath === null ? "deleted" : file.oldPath !== file.newPath ? "renamed" : null;
  return (
    <div className="overflow-hidden rounded-md border border-border">
      <button type="button" onClick={() => setOpen((o) => !o)} aria-expanded={open} className="flex w-full items-center gap-2 bg-surface-2/70 px-2.5 py-1.5 text-left hover:bg-surface-2">
        {open ? <ChevronDown className="size-3.5 text-muted-foreground" aria-hidden /> : <ChevronRight className="size-3.5 text-muted-foreground" aria-hidden />}
        <FileCode className="size-3.5 text-muted-foreground" aria-hidden />
        <code className="min-w-0 flex-1 truncate font-mono text-xs">
          {state === "renamed" ? `${file.oldPath} → ${file.newPath}` : path}
        </code>
        {state ? <span className="text-2xs text-muted-foreground">{state}</span> : null}
        <span className="font-mono text-2xs tabular" aria-label={`${file.additions} additions, ${file.deletions} deletions`}>
          <span style={{ color: "var(--diff-add-strong)" }}>+{file.additions}</span> <span style={{ color: "var(--diff-del-strong)" }}>−{file.deletions}</span>
        </span>
      </button>
      {open ? (
        file.isBinary ? (
          <p className="px-3 py-2 text-xs text-muted-foreground">Binary file not shown.</p>
        ) : (
          <div className="scrollbar-thin overflow-x-auto">
            <table className="w-full border-collapse font-mono text-xs leading-5">
              <tbody>
                {file.hunks.map((h, hi) => (
                  <React.Fragment key={hi}>
                    <tr style={{ background: "var(--diff-hunk)" }}>
                      <td colSpan={4} className="px-2.5 py-0.5 text-muted-foreground select-none">
                        {h.header}
                      </td>
                    </tr>
                    {h.lines.map((l, li) => (
                      <tr key={li} data-diff={l.kind} style={l.kind === "add" ? { background: "var(--diff-add)" } : l.kind === "del" ? { background: "var(--diff-del)" } : undefined}>
                        <td className="w-10 min-w-10 border-r border-border px-1.5 text-right text-subtle-foreground select-none tabular">{l.oldNo ?? ""}</td>
                        <td className="w-10 min-w-10 border-r border-border px-1.5 text-right text-subtle-foreground select-none tabular">{l.newNo ?? ""}</td>
                        <td className="w-5 min-w-5 text-center font-semibold select-none" style={{ color: l.kind === "add" ? "var(--diff-add-strong)" : l.kind === "del" ? "var(--diff-del-strong)" : undefined }}>
                          <span aria-hidden>{l.kind === "add" ? "+" : l.kind === "del" ? "−" : ""}</span>
                          <span className="sr-only">{l.kind === "add" ? "added" : l.kind === "del" ? "removed" : ""}</span>
                        </td>
                        <td className={cn("pr-3 whitespace-pre", l.kind === "meta" && "text-subtle-foreground italic")}>{l.text || " "}</td>
                      </tr>
                    ))}
                  </React.Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )
      ) : null}
    </div>
  );
}

/**
 * Readable unified-diff viewer: per-file collapsible blocks, old/new line numbers, +/− markers
 * (not colour alone) and a summary line. Accepts raw diff text as produced by `git diff`.
 */
export function CodeDiffViewer({ diff, className, emptyLabel = "No changes in this diff." }: { diff: string | null | undefined; className?: string; emptyLabel?: string }) {
  const files = React.useMemo(() => (diff ? parseUnifiedDiff(diff) : []), [diff]);
  if (!diff || !diff.trim()) return <EmptyState compact title={emptyLabel} className={className} />;
  if (files.length === 0) {
    // not a parseable unified diff: show verbatim rather than hiding content
    return <pre className={cn("scrollbar-thin overflow-auto rounded-md border border-border bg-surface-2/50 p-3 font-mono text-xs whitespace-pre", className)}>{diff}</pre>;
  }
  const add = files.reduce((n, f) => n + f.additions, 0);
  const del = files.reduce((n, f) => n + f.deletions, 0);
  return (
    <div className={cn("space-y-2", className)} data-testid="code-diff">
      <p className="text-xs text-muted-foreground">
        {files.length} {files.length === 1 ? "file" : "files"} changed · <span style={{ color: "var(--diff-add-strong)" }}>+{add}</span> <span style={{ color: "var(--diff-del-strong)" }}>−{del}</span>
      </p>
      {files.map((f, i) => (
        <FileBlock key={i} file={f} defaultOpen={files.length <= 8} />
      ))}
    </div>
  );
}
