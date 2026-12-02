"use client";

import { ChevronDown, ChevronRight } from "lucide-react";
import * as React from "react";

import { cn } from "@/lib/utils";

import { CopyButton } from "./misc";

function Scalar({ value }: { value: unknown }) {
  if (value === null) return <span className="text-subtle-foreground">null</span>;
  if (typeof value === "string") return <span className="break-words whitespace-pre-wrap text-success">&quot;{value}&quot;</span>;
  if (typeof value === "number") return <span className="text-info">{String(value)}</span>;
  if (typeof value === "boolean") return <span className="text-warning">{String(value)}</span>;
  return <span>{String(value)}</span>;
}

function Node({ name, value, depth, expandDepth }: { name?: string; value: unknown; depth: number; expandDepth: number }) {
  const isObj = value !== null && typeof value === "object";
  const [open, setOpen] = React.useState(depth < expandDepth);
  const label = name !== undefined ? <span className="text-accent-text">{name}</span> : null;

  if (!isObj) {
    return (
      <div className="flex gap-1.5 pl-4">
        {label ? <span className="shrink-0">{label}:</span> : null}
        <Scalar value={value} />
      </div>
    );
  }
  const entries: [string, unknown][] = Array.isArray(value) ? value.map((v, i) => [String(i), v]) : Object.entries(value as Record<string, unknown>);
  const [l, r] = Array.isArray(value) ? ["[", "]"] : ["{", "}"];
  if (entries.length === 0) {
    return (
      <div className="flex gap-1.5 pl-4">
        {label ? <span>{label}:</span> : null}
        <span className="text-subtle-foreground">
          {l}
          {r}
        </span>
      </div>
    );
  }
  return (
    <div>
      <button type="button" aria-expanded={open} onClick={() => setOpen((o) => !o)} className="flex w-full items-center gap-0.5 rounded-sm text-left hover:bg-surface-2">
        {open ? <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" aria-hidden /> : <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />}
        {label ? <span>{label}:</span> : null}
        <span className="ml-1 text-subtle-foreground">
          {l}
          {open ? "" : ` ${entries.length} ${Array.isArray(value) ? (entries.length === 1 ? "item" : "items") : entries.length === 1 ? "key" : "keys"} ${r}`}
        </span>
      </button>
      {open ? (
        <div className="ml-[7px] border-l border-border pl-2">
          {entries.map(([k, v]) => (
            <Node key={k} name={Array.isArray(value) ? undefined : k} value={v} depth={depth + 1} expandDepth={expandDepth} />
          ))}
          <div className="pl-1 text-subtle-foreground">{r}</div>
        </div>
      ) : null}
    </div>
  );
}

/**
 * Collapsible JSON tree for configs, manifests, payloads and metric details.
 * `expandDepth` controls how many levels start expanded; the copy button always copies the full document.
 */
export function JsonViewer({ value, expandDepth = 1, className, maxHeight = true, label = "JSON" }: { value: unknown; expandDepth?: number; className?: string; maxHeight?: boolean; label?: string }) {
  const text = React.useMemo(() => {
    try {
      return JSON.stringify(value, null, 2) ?? "undefined";
    } catch {
      return String(value);
    }
  }, [value]);
  return (
    <div role="group" aria-label={label} className={cn("relative rounded-md border border-border bg-surface-2/50 font-mono text-xs leading-relaxed", className)}>
      <div className="absolute top-1 right-1 z-10">
        <CopyButton value={text} label="Copy JSON" />
      </div>
      <div className={cn("scrollbar-thin overflow-auto py-2 pr-8 pl-1", maxHeight && "max-h-[28rem]")}>
        {value !== null && typeof value === "object" ? <Node value={value} depth={0} expandDepth={expandDepth} /> : <Node value={value} depth={0} expandDepth={0} />}
      </div>
    </div>
  );
}
