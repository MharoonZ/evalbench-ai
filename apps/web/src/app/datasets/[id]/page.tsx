"use client";

import { useParams } from "next/navigation";

import { DatasetDetailPage } from "@/features/datasets/dataset-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <DatasetDetailPage id={id} />;
}
