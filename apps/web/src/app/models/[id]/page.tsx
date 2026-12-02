"use client";

import { useParams } from "next/navigation";

import { PageHeader } from "@/components/shared/page-header";
import { MockBadge } from "@/components/shared/provenance";
import { ErrorState, LoadingState } from "@/components/shared/states";
import { Badge } from "@/components/ui/badge";
import { ModelForm } from "@/features/models/model-form";
import { useModel } from "@/lib/api/hooks";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  const q = useModel(id);
  const m = q.data;
  return (
    <>
      <PageHeader
        title={m?.name ?? "Model"}
        breadcrumbs={[{ label: "Models", href: "/models" }, { label: m?.name ?? "…" }]}
        badges={
          m ? (
            <>
              {m.is_mock ? <MockBadge /> : null}
              {m.archived ? <Badge variant="neutral">Archived</Badge> : null}
            </>
          ) : null
        }
        description={m ? <span className="font-mono text-xs">{m.provider} · {m.model_id}</span> : undefined}
      />
      {m ? <ModelForm key={`${m.id}:${m.updated_at}`} projectId={m.project_id} model={m} /> : q.isError ? <ErrorState error={q.error} onRetry={() => void q.refetch()} /> : <LoadingState variant="form" rows={8} />}
    </>
  );
}
