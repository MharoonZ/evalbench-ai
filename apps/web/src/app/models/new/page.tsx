"use client";

import { PageHeader } from "@/components/shared/page-header";
import { ModelForm } from "@/features/models/model-form";
import { ProjectScope } from "@/lib/project";

export default function Page() {
  return (
    <>
      <PageHeader title="Add model" breadcrumbs={[{ label: "Models", href: "/models" }, { label: "New" }]} description="Register a model endpoint. The form checks the configuration against the provider's capabilities while you type." />
      <ProjectScope>{(projectId) => <ModelForm projectId={projectId} model={null} />}</ProjectScope>
    </>
  );
}
