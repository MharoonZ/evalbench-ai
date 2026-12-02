"use client";

import { useParams } from "next/navigation";

import { CodingTaskPage } from "@/features/coding/task-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <CodingTaskPage key={id} id={decodeURIComponent(id)} />;
}
