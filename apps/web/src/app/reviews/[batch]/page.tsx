"use client";

import { useParams } from "next/navigation";

import { ReviewBatchPage } from "@/features/reviews/batch-page";

export default function Page() {
  const { batch } = useParams<{ batch: string }>();
  return <ReviewBatchPage batch={decodeURIComponent(batch)} />;
}
