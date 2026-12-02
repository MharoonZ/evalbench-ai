"use client";

import { useParams } from "next/navigation";

import { SafetyEvaluationPage } from "@/features/safety/evaluation-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <SafetyEvaluationPage key={id} id={decodeURIComponent(id)} />;
}
