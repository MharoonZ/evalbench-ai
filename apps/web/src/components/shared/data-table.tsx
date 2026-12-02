"use client";

import { ArrowDown, ArrowUp, ChevronsUpDown } from "lucide-react";
import * as React from "react";

import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/utils";

import { Pagination } from "./misc";
import { EmptyState, ErrorState, LoadingState } from "./states";

export interface Column<T> {
  id: string;
  header: React.ReactNode;
  cell: (row: T, index: number) => React.ReactNode;
  /** Enables client-side sorting on this column (sorts the rows currently loaded). */
  sortValue?: (row: T) => string | number | boolean | null | undefined;
  align?: "left" | "right" | "center";
  className?: string;
  headerClassName?: string;
  /** Accessible name when `header` is not plain text. */
  label?: string;
}

export interface DataTableProps<T> {
  columns: Column<T>[];
  rows: T[] | undefined;
  rowKey: (row: T) => string;
  /** Accessible table caption (visually hidden). */
  caption: string;
  isLoading?: boolean;
  /** True while a background refetch is in flight: rows stay visible at reduced opacity. */
  isFetching?: boolean;
  error?: unknown;
  onRetry?: () => void;
  empty?: React.ReactNode;
  /** Filter controls rendered in one row above the table. */
  toolbar?: React.ReactNode;
  /** Server-side pagination (limit/offset). Omit for unpaginated tables. */
  pagination?: { total: number; limit: number; offset: number; onChange: (offset: number) => void; noun?: string };
  onRowClick?: (row: T) => void;
  selectedKey?: string | null;
  initialSort?: { id: string; desc?: boolean };
  dense?: boolean;
  className?: string;
  skeletonRows?: number;
}

/**
 * Dense, accessible data table with client-side sorting, optional server-side pagination, a filter
 * toolbar slot and built-in loading / empty / error states.
 */
export function DataTable<T>({
  columns,
  rows,
  rowKey,
  caption,
  isLoading,
  isFetching,
  error,
  onRetry,
  empty,
  toolbar,
  pagination,
  onRowClick,
  selectedKey,
  initialSort,
  dense,
  className,
  skeletonRows = 6,
}: DataTableProps<T>) {
  const [sort, setSort] = React.useState<{ id: string; desc: boolean } | null>(initialSort ? { id: initialSort.id, desc: !!initialSort.desc } : null);

  const sorted = React.useMemo(() => {
    if (!rows) return rows;
    const col = sort ? columns.find((c) => c.id === sort.id) : undefined;
    if (!sort || !col?.sortValue) return rows;
    const get = col.sortValue;
    const dir = sort.desc ? -1 : 1;
    return [...rows].sort((a, b) => {
      const va = get(a);
      const vb = get(b);
      // missing values always sort last, regardless of direction
      const ma = va === null || va === undefined || (typeof va === "number" && Number.isNaN(va));
      const mb = vb === null || vb === undefined || (typeof vb === "number" && Number.isNaN(vb));
      if (ma || mb) return ma === mb ? 0 : ma ? 1 : -1;
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
      return String(va).localeCompare(String(vb), undefined, { numeric: true }) * dir;
    });
  }, [rows, sort, columns]);

  const toggle = (id: string) => setSort((s) => (s?.id !== id ? { id, desc: false } : s.desc ? null : { id, desc: true }));
  const alignCls = (a?: string) => (a === "right" ? "text-right" : a === "center" ? "text-center" : "text-left");

  let body: React.ReactNode;
  if (sorted && sorted.length > 0) {
    body = (
      <Table className={cn(isFetching && "opacity-60 transition-opacity")}>
        <caption className="sr-only">{caption}</caption>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            {columns.map((c) => {
              const active = sort?.id === c.id;
              return (
                <TableHead key={c.id} className={cn(alignCls(c.align), c.headerClassName)} aria-sort={c.sortValue ? (active ? (sort.desc ? "descending" : "ascending") : "none") : undefined}>
                  {c.sortValue ? (
                    <button type="button" onClick={() => toggle(c.id)} className={cn("-mx-1 inline-flex items-center gap-1 rounded-sm px-1 uppercase hover:text-foreground", active && "text-foreground")}>
                      {c.header}
                      {active ? sort.desc ? <ArrowDown className="size-3" aria-hidden /> : <ArrowUp className="size-3" aria-hidden /> : <ChevronsUpDown className="size-3 opacity-50" aria-hidden />}
                    </button>
                  ) : (
                    c.header
                  )}
                </TableHead>
              );
            })}
          </TableRow>
        </TableHeader>
        <TableBody>
          {sorted.map((row, i) => {
            const key = rowKey(row);
            return (
              <TableRow
                key={key}
                data-selected={selectedKey === key}
                data-row-key={key}
                className={cn(onRowClick && "cursor-pointer")}
                tabIndex={onRowClick ? 0 : undefined}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                onKeyDown={
                  onRowClick
                    ? (e) => {
                        if (e.key === "Enter" && e.target === e.currentTarget) onRowClick(row);
                      }
                    : undefined
                }
              >
                {columns.map((c) => (
                  <TableCell key={c.id} className={cn(alignCls(c.align), dense && "py-1.5", c.className)}>
                    {c.cell(row, i)}
                  </TableCell>
                ))}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    );
  } else if (error && !rows) {
    body = <ErrorState error={error} onRetry={onRetry} compact />;
  } else if (isLoading || rows === undefined) {
    body = <LoadingState variant="table" rows={skeletonRows} />;
  } else {
    body = empty ?? <EmptyState title="Nothing to show" compact />;
  }

  return (
    <div className={cn("overflow-hidden rounded-lg border border-border bg-surface shadow-card", className)}>
      {toolbar ? <div className="flex flex-wrap items-end gap-2 border-b border-border px-3 py-2.5">{toolbar}</div> : null}
      {error && rows ? (
        <div role="alert" className="border-b border-border bg-danger-soft/60 px-3 py-1.5 text-xs text-danger">
          Refresh failed; showing the last loaded rows.
        </div>
      ) : null}
      {body}
      {pagination && (rows?.length || pagination.offset > 0) ? <Pagination {...pagination} className="border-t border-border" /> : null}
    </div>
  );
}

/** Labelled filter control for DataTable toolbars. */
export function FilterField({ label, children, className }: { label: string; children: React.ReactElement<{ id?: string }>; className?: string }) {
  const id = React.useId();
  return (
    <div className={cn("flex flex-col gap-1", className)}>
      <label htmlFor={id} className="text-2xs font-medium tracking-wide text-subtle-foreground uppercase">
        {label}
      </label>
      {React.cloneElement(children, { id })}
    </div>
  );
}
