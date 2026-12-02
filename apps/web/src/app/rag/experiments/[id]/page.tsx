"use client";

import { useParams } from "next/navigation";

import { RagExperimentPage } from "@/features/rag/experiment-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <RagExperimentPage key={id} id={decodeURIComponent(id)} />;
}
