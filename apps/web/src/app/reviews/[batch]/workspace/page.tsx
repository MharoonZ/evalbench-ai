"use client";

import { useParams } from "next/navigation";

import { ReviewWorkspacePage } from "@/features/reviews/workspace";

export default function Page() {
  const { batch } = useParams<{ batch: string }>();
  return <ReviewWorkspacePage batch={decodeURIComponent(batch)} />;
}
