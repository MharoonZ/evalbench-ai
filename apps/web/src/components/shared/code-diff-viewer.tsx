"use client";

import { ChevronDown, ChevronRight, FileCode } from "lucide-react";
import * as React from "react";

import { cn } from "@/lib/utils";

import { EmptyState } from "./states";

export interface DiffLine {
  kind: "context" | "add" | "del" | "meta";
  text: string;
  oldNo: number | null;
  newNo: number | null;
}
export interface DiffHunk {
  header: string;
  lines: DiffLine[];
}
export interface DiffFile {
  oldPath: string | null;
  newPath: string | null;
  hunks: DiffHunk[];
  additions: number;
  deletions: number;
  isBinary: boolean;
}

/** Parse a unified diff (git or plain `diff -u`) into files → hunks → numbered lines. */
export function parseUnifiedDiff(diff: string): DiffFile[] {
  const files: DiffFile[] = [];
  let file: DiffFile | null = null;
  let hunk: DiffHunk | null = null;
  let oldNo = 0;
  let newNo = 0;
  // lines still expected by the current hunk header; when both reach 0 the hunk is complete
  let oldLeft = 0;
  let newLeft = 0;
  const clean = (p: string) => {
    const s = p.trim().split("\t")[0];
    if (s === "/dev/null") return null;
    return s.replace(/^[ab]\//, "");
  };
  const start = (): DiffFile => {
    const f: DiffFile = { oldPath: null, newPath: null, hunks: [], additions: 0, deletions: 0, isBinary: false };
    files.push(f);
    hunk = null;
    oldLeft = 0;
    newLeft = 0;
    return f;
  };
  const lines = diff.replace(/\r\n/g, "\n").split("\n");
  for (let i = 0; i < lines.length; i += 1) {
    const raw = lines[i];
    const inHunk = hunk !== null && (oldLeft > 0 || newLeft > 0);
    if (!inHunk) {
      if (raw.startsWith("diff --git ")) {
        file = start();
        const m = /^diff --git a\/(.+?) b\/(.+)$/.exec(raw);
        if (m) {
          file.oldPath = m[1];
          file.newPath = m[2];
        }
        continue;
      }
      if (raw.startsWith("--- ") && (lines[i + 1] ?? "").startsWith("+++ ")) {
        if (!file || file.hunks.length > 0) file = start();
        file.oldPath = clean(raw.slice(4));
        file.newPath = clean(lines[i + 1].slice(4));
        i += 1;
        continue;
      }
      if (raw.startsWith("Binary files ") || raw.startsWith("GIT binary patch")) {
        if (!file) file = start();
        file.isBinary = true;
        continue;
      }
      const h = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(raw);
      if (h) {
        if (!file) file = start();
        oldNo = Number(h[1]);
        newNo = Number(h[3]);
        oldLeft = h[2] === undefined ? 1 : Number(h[2]);
        newLeft = h[4] === undefined ? 1 : Number(h[4]);
        hunk = { header: raw, lines: [] };
        file.hunks.push(hunk);
        continue;
      }
      if (raw.startsWith("\\") && hunk) hunk.lines.push({ kind: "meta", text: raw, oldNo: null, newNo: null });
      continue; // preamble (index, mode lines…) or trailing text
    }
    if (!hunk || !file) continue;
    if (raw.startsWith("+")) {
      hunk.lines.push({ kind: "add", text: raw.slice(1), oldNo: null, newNo: newNo++ });
      file.additions += 1;
      newLeft -= 1;
    } else if (raw.startsWith("-")) {
      hunk.lines.push({ kind: "del", text: raw.slice(1), oldNo: oldNo++, newNo: null });
      file.deletions += 1;
      oldLeft -= 1;
    } else if (raw.startsWith("\\")) {
      hunk.lines.push({ kind: "meta", text: raw, oldNo: null, newNo: null });
    } else {
      // context line (a completely empty line is a context line whose leading space was stripped)
      hunk.lines.push({ kind: "context", text: raw.slice(1), oldNo: oldNo++, newNo: newNo++ });
      oldLeft -= 1;
      newLeft -= 1;
    }
  }
  return files.filter((f) => f.hunks.length > 0 || f.isBinary || f.oldPath || f.newPath);
}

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
