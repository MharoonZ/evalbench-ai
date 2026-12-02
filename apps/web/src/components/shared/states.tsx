"use client";

import { CircleAlert, Inbox, RotateCw, WifiOff } from "lucide-react";
import * as React from "react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, errorMessage } from "@/lib/api/client";
import { cn } from "@/lib/utils";

/** Empty collection / nothing-to-show state with an optional call to action. */
export function EmptyState({
  title,
  description,
  action,
  icon: Icon = Inbox,
  className,
  compact,
}: {
  title: string;
  description?: React.ReactNode;
  action?: React.ReactNode;
  icon?: React.ComponentType<{ className?: string }>;
  className?: string;
  compact?: boolean;
}) {
  return (
    <div data-testid="empty-state" className={cn("flex flex-col items-center justify-center gap-2 text-center", compact ? "px-4 py-8" : "px-6 py-14", className)}>
      <div className="flex size-9 items-center justify-center rounded-full bg-surface-2 text-muted-foreground">
        <Icon className="size-4" />
      </div>
      <p className="text-sm font-medium">{title}</p>
      {description ? <div className="max-w-md text-sm text-muted-foreground">{description}</div> : null}
      {action ? <div className="mt-2 flex flex-wrap justify-center gap-2">{action}</div> : null}
    </div>
  );
}

/**
 * Error state. Shows the server's own message (and validation details) and a retry button.
 * Use for failed queries: `<ErrorState error={query.error} onRetry={query.refetch} />`.
 */
export function ErrorState({ error, onRetry, title, className, compact }: { error: unknown; onRetry?: () => void; title?: string; className?: string; compact?: boolean }) {
  const api = error instanceof ApiError ? error : null;
  const network = api?.isNetwork ?? false;
  const Icon = network ? WifiOff : CircleAlert;
  const heading = title ?? (network ? "API unreachable" : api?.status === 404 ? "Not found" : api?.status === 403 ? "Not allowed" : api?.status === 401 ? "Authentication required" : "Something went wrong");
  return (
    <div role="alert" data-testid="error-state" className={cn("flex flex-col items-center justify-center gap-2 text-center", compact ? "px-4 py-8" : "px-6 py-14", className)}>
      <div className="flex size-9 items-center justify-center rounded-full bg-danger-soft text-danger">
        <Icon className="size-4" />
      </div>
      <p className="text-sm font-medium">{heading}</p>
      <p className="max-w-lg text-sm text-muted-foreground">{errorMessage(error)}</p>
      {api && api.detailLines.length ? (
        <ul className="max-w-lg list-disc space-y-0.5 pl-5 text-left text-xs text-muted-foreground">
          {api.detailLines.slice(0, 8).map((l, i) => (
            <li key={i}>{l}</li>
          ))}
        </ul>
      ) : null}
      {api && !network ? (
        <p className="font-mono text-2xs text-subtle-foreground">
          HTTP {api.status} · {api.code}
        </p>
      ) : null}
      {onRetry ? (
        <Button variant="secondary" size="sm" className="mt-2" onClick={() => onRetry()}>
          <RotateCw /> Retry
        </Button>
      ) : null}
    </div>
  );
}

/** Skeleton placeholders. `variant` picks a shape that matches the content being loaded. */
export function LoadingState({ variant = "table", rows = 6, className, label = "Loading…" }: { variant?: "table" | "cards" | "detail" | "chart" | "form"; rows?: number; className?: string; label?: string }) {
  return (
    <div role="status" aria-live="polite" aria-busy="true" className={cn("w-full", className)}>
      <span className="sr-only">{label}</span>
      {variant === "table" ? (
        <div className="divide-y divide-border">
          <div className="flex gap-4 px-3 py-2.5">
            {[18, 26, 14, 14, 12].map((w, i) => (
              <Skeleton key={i} className="h-3" style={{ width: `${w}%` }} />
            ))}
          </div>
          {Array.from({ length: rows }).map((_, r) => (
            <div key={r} className="flex gap-4 px-3 py-3">
              {[18, 26, 14, 14, 12].map((w, i) => (
                <Skeleton key={i} className="h-4" style={{ width: `${w - ((r + i) % 3) * 3}%` }} />
              ))}
            </div>
          ))}
        </div>
      ) : null}
      {variant === "cards" ? (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {Array.from({ length: rows }).map((_, i) => (
            <div key={i} className="rounded-lg border border-border bg-surface p-4">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="mt-3 h-7 w-20" />
              <Skeleton className="mt-3 h-3 w-32" />
            </div>
          ))}
        </div>
      ) : null}
      {variant === "chart" ? (
        <div className="flex h-56 items-end gap-3 px-4 pb-4">
          {[40, 65, 50, 80, 60, 72, 45, 68].map((h, i) => (
            <Skeleton key={i} className="flex-1 rounded-t-md rounded-b-none" style={{ height: `${h}%` }} />
          ))}
        </div>
      ) : null}
      {variant === "detail" ? (
        <div className="space-y-5">
          <Skeleton className="h-6 w-72" />
          <Skeleton className="h-4 w-96 max-w-full" />
          <div className="grid gap-4 md:grid-cols-3">
            <Skeleton className="h-28" />
            <Skeleton className="h-28" />
            <Skeleton className="h-28" />
          </div>
          <Skeleton className="h-64" />
        </div>
      ) : null}
      {variant === "form" ? (
        <div className="space-y-5">
          {Array.from({ length: rows }).map((_, i) => (
            <div key={i} className="space-y-2">
              <Skeleton className="h-3 w-28" />
              <Skeleton className="h-8 w-full max-w-lg" />
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** Convenience wrapper for the common query → loading / error / empty / content switch. */
export function QueryBoundary<T>({
  query,
  children,
  loading,
  isEmpty,
  empty,
}: {
  query: { data: T | undefined; error: unknown; isPending: boolean; isError: boolean; refetch: () => unknown };
  children: (data: T) => React.ReactNode;
  loading?: React.ReactNode;
  isEmpty?: (data: T) => boolean;
  empty?: React.ReactNode;
}) {
  if (query.data !== undefined) {
    if (isEmpty?.(query.data) && empty) return <>{empty}</>;
    return <>{children(query.data)}</>;
  }
  if (query.isError) return <ErrorState error={query.error} onRetry={() => void query.refetch()} />;
  return <>{loading ?? <LoadingState />}</>;
}
