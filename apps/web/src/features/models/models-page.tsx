"use client";

import { KeyRound, Plus, TriangleAlert } from "lucide-react";
import Link from "next/link";
import * as React from "react";

import { DataTable, type Column } from "@/components/shared/data-table";
import { Mono, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { MockBadge } from "@/components/shared/provenance";
import { EmptyState } from "@/components/shared/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { Tooltip } from "@/components/ui/tooltip";
import { useModels } from "@/lib/api/hooks";
import type { ModelConfig } from "@/lib/api/types";
import { ProjectScope } from "@/lib/project";

export function KeyStatus({ model }: { model: Pick<ModelConfig, "api_key_env" | "api_key_present" | "capabilities"> }) {
  const env = model.api_key_env ?? model.capabilities.default_api_key_env;
  if (!env) return <span className="text-xs text-subtle-foreground">not required</span>;
  return (
    <Tooltip content={model.api_key_present ? `The API process has ${env} set. The value is never sent to the browser.` : `${env} is not set in the API process, so calls to this model will fail.`}>
      <span tabIndex={0} className="inline-flex items-center gap-1.5 rounded-sm">
        <code className="font-mono text-xs">{env}</code>
        <Badge variant={model.api_key_present ? "success" : "danger"}>
          <KeyRound aria-hidden /> {model.api_key_present ? "set" : "not set"}
        </Badge>
      </span>
    </Tooltip>
  );
}

function ModelsTable({ projectId }: { projectId: string }) {
  const [archived, setArchived] = React.useState(false);
  const q = useModels(projectId, archived);
  const columns: Column<ModelConfig>[] = [
    {
      id: "name",
      header: "Name",
      sortValue: (m) => m.name,
      cell: (m) => (
        <div className="flex items-center gap-2">
          <Link href={`/models/${m.id}`} className="font-medium hover:text-accent-text hover:underline">
            {m.name}
          </Link>
          {m.is_mock ? <MockBadge /> : null}
          {m.archived ? <Badge variant="neutral">Archived</Badge> : null}
        </div>
      ),
    },
    { id: "provider", header: "Provider", sortValue: (m) => m.provider, cell: (m) => <span className="font-mono text-xs">{m.provider}</span> },
    {
      id: "model",
      header: "Model identifier",
      sortValue: (m) => m.model_id,
      cell: (m) => (
        <span className="font-mono text-xs">
          {m.model_id}
          {m.revision ? <span className="text-muted-foreground">@{m.revision}</span> : null}
        </span>
      ),
    },
    { id: "key", header: "API key variable", cell: (m) => <KeyStatus model={m} /> },
    {
      id: "params",
      header: "Sampling",
      cell: (m) => (
        <span className="font-mono text-xs text-muted-foreground">
          T={m.params.temperature ?? "n/a"} · max {m.params.max_output_tokens} · seed {m.params.seed ?? "none"}
        </span>
      ),
    },
    {
      id: "issues",
      header: "Issues",
      sortValue: (m) => m.issues.length,
      cell: (m) => {
        const errors = m.issues.filter((i) => i.level === "error").length;
        const warnings = m.issues.length - errors;
        if (m.issues.length === 0) return <span className="text-xs text-subtle-foreground">none</span>;
        return (
          <Tooltip content={<ul className="list-disc space-y-0.5 pl-3.5">{m.issues.map((i, k) => <li key={k}>{i.field ? `${i.field}: ` : ""}{i.message}</li>)}</ul>}>
            <Badge variant={errors ? "danger" : "warning"} tabIndex={0}>
              <TriangleAlert aria-hidden /> {errors ? `${errors} error${errors > 1 ? "s" : ""}` : ""}
              {errors && warnings ? ", " : ""}
              {warnings ? `${warnings} warning${warnings > 1 ? "s" : ""}` : ""}
            </Badge>
          </Tooltip>
        );
      },
    },
    { id: "checksum", header: "Config checksum", cell: (m) => <Mono value={m.config_checksum} truncate={10} /> },
    { id: "updated", header: "Updated", align: "right", sortValue: (m) => m.updated_at, cell: (m) => <TimeAgo value={m.updated_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <DataTable
      caption="Model configurations"
      columns={columns}
      rows={q.data?.items}
      rowKey={(m) => m.id}
      isLoading={q.isPending}
      isFetching={q.isFetching && !q.isPending}
      error={q.error}
      onRetry={() => void q.refetch()}
      toolbar={
        <div className="flex items-center gap-2 py-0.5">
          <Switch id="show-archived" checked={archived} onCheckedChange={setArchived} />
          <Label htmlFor="show-archived" className="text-xs text-muted-foreground">
            Show archived
          </Label>
          <span className="ml-3 text-xs text-muted-foreground">{q.data ? `${q.data.total} configuration${q.data.total === 1 ? "" : "s"}` : ""}</span>
        </div>
      }
      empty={
        <EmptyState
          title="No model configurations"
          description="Register a model endpoint (or a mock provider for offline demos) to evaluate it."
          action={
            <Button asChild size="sm">
              <Link href="/models/new">
                <Plus /> Add model
              </Link>
            </Button>
          }
        />
      }
    />
  );
}

export function ModelsPage() {
  return (
    <>
      <PageHeader
        title="Models"
        description="Model configurations of this project. Runs store a snapshot of the configuration they were created with, so editing a model never changes past results."
        actions={
          <Button asChild>
            <Link href="/models/new">
              <Plus /> Add model
            </Link>
          </Button>
        }
      />
      <ProjectScope>{(projectId) => <ModelsTable projectId={projectId} />}</ProjectScope>
    </>
  );
}
