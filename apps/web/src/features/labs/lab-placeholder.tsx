"use client";

import { CircleCheck, CircleDashed, Construction } from "lucide-react";
import * as React from "react";

import { PageHeader } from "@/components/shared/page-header";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { API_PREFIX } from "@/lib/api/config";
import { useOpenApi } from "@/lib/api/hooks";

export interface LabSpec {
  title: string;
  description: string;
  /** Path prefixes (below /api/v1) that belong to this laboratory, e.g. ["/rag"]. */
  apiPrefixes: string[];
  /** What the finished page will show. Plain statements of scope — never numbers. */
  planned: string[];
}

/**
 * Honest placeholder for laboratory sections whose UI is not connected yet.
 * It probes the live OpenAPI document for the section's endpoints and lists what it finds; it never
 * renders sample numbers or charts. Replace the page that uses it with the real implementation
 * (see README "Adding a lab page").
 */
export function LabPlaceholder({ spec }: { spec: LabSpec }) {
  const openapi = useOpenApi();
  const endpoints = React.useMemo(() => {
    if (!openapi.data) return [];
    const out: { method: string; path: string; summary: string }[] = [];
    for (const [path, methods] of Object.entries(openapi.data.paths ?? {})) {
      const rel = path.startsWith(API_PREFIX) ? path.slice(API_PREFIX.length) : path;
      if (!spec.apiPrefixes.some((p) => rel === p || rel.startsWith(`${p}/`))) continue;
      for (const [method, op] of Object.entries(methods)) {
        out.push({ method: method.toUpperCase(), path: rel, summary: (op.summary ?? op.description ?? "").split("\n")[0] });
      }
    }
    return out.sort((a, b) => a.path.localeCompare(b.path) || a.method.localeCompare(b.method));
  }, [openapi.data, spec.apiPrefixes]);
  const available = endpoints.length > 0;

  return (
    <>
      <PageHeader title={spec.title} description={spec.description} badges={<Badge variant="outline">UI not connected yet</Badge>} />
      <div className="grid gap-4 lg:grid-cols-5" data-testid="lab-placeholder">
        <Card className="lg:col-span-3">
          <CardHeader>
            <div className="flex items-center gap-2">
              <Construction className="size-4 text-muted-foreground" aria-hidden />
              <CardTitle>This section is being connected</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <p className="text-sm text-muted-foreground">
              The dashboard for this laboratory has not been wired to the API yet, so there is nothing to display. No placeholder charts or example numbers are shown here on purpose: results appear only once they are produced by real jobs and stored by the API.
            </p>
            <div>
              <p className="mb-2 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">What will appear here</p>
              <ul className="space-y-1.5">
                {spec.planned.map((p) => (
                  <li key={p} className="flex gap-2 text-sm">
                    <CircleDashed className="mt-0.5 size-4 shrink-0 text-subtle-foreground" aria-hidden />
                    {p}
                  </li>
                ))}
              </ul>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>API probe</CardTitle>
              <CardDescription>
                Checked live against the server&apos;s OpenAPI document for paths under{" "}
                {spec.apiPrefixes.map((p, i) => (
                  <React.Fragment key={p}>
                    {i > 0 ? ", " : ""}
                    <code className="font-mono">{API_PREFIX + p}</code>
                  </React.Fragment>
                ))}
                .
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {openapi.isError ? (
              <ErrorState compact error={openapi.error} onRetry={() => void openapi.refetch()} title="Could not read the OpenAPI document" />
            ) : !openapi.data ? (
              <LoadingState variant="form" rows={3} />
            ) : available ? (
              <div className="space-y-3">
                <Alert tone="success" title={`Backend endpoints found (${endpoints.length})`}>
                  The API for this laboratory is deployed on the connected server. Only the dashboard page is still missing; until then use the API or the CLI directly.
                </Alert>
                <ul className="scrollbar-thin max-h-72 space-y-1 overflow-auto" aria-label="Detected endpoints">
                  {endpoints.map((e) => (
                    <li key={`${e.method} ${e.path}`} className="flex items-baseline gap-2 text-xs">
                      <CircleCheck className="size-3 shrink-0 translate-y-0.5 text-success" aria-hidden />
                      <span className="w-12 shrink-0 font-mono font-semibold text-muted-foreground">{e.method}</span>
                      <code className="min-w-0 font-mono break-all" title={e.summary}>
                        {e.path}
                      </code>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              <Alert tone="neutral" title="No endpoints deployed yet">
                The connected API does not expose any endpoint for this laboratory, so neither the backend nor this page can produce results yet.
              </Alert>
            )}
          </CardContent>
        </Card>
      </div>
    </>
  );
}
