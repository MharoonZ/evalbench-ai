"use client";

import { useParams } from "next/navigation";

import { RunDetailPage } from "@/features/runs/run-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <RunDetailPage key={id} id={id} />;
}
