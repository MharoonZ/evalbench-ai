"use client";

import { useParams } from "next/navigation";

import { BenchmarkDetailPage } from "@/features/inference/benchmark-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <BenchmarkDetailPage key={id} id={decodeURIComponent(id)} />;
}
