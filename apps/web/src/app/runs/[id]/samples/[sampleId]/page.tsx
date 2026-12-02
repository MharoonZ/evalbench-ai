"use client";

import { useParams } from "next/navigation";

import { SampleDetailPage } from "@/features/runs/sample-detail";

export default function Page() {
  const { id, sampleId } = useParams<{ id: string; sampleId: string }>();
  return <SampleDetailPage key={sampleId} runId={id} sampleId={sampleId} />;
}
