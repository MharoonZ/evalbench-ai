"use client";

import { useParams } from "next/navigation";

import { MlExperimentPage } from "@/features/ml/experiment-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <MlExperimentPage key={id} id={decodeURIComponent(id)} />;
}
