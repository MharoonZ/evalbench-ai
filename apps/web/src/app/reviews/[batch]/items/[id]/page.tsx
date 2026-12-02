"use client";

import { useParams } from "next/navigation";

import { ReviewItemPage } from "@/features/reviews/item-detail";

export default function Page() {
  const { batch, id } = useParams<{ batch: string; id: string }>();
  return <ReviewItemPage batch={decodeURIComponent(batch)} id={id} />;
}
