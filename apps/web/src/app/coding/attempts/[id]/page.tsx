"use client";

import { useParams } from "next/navigation";

import { CodingAttemptPage } from "@/features/coding/attempt-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <CodingAttemptPage key={id} id={decodeURIComponent(id)} />;
}
