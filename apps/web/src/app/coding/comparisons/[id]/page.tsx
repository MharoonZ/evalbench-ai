"use client";

import { useParams } from "next/navigation";

import { CodingComparisonPage } from "@/features/coding/comparison-page";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <CodingComparisonPage key={id} id={decodeURIComponent(id)} />;
}
