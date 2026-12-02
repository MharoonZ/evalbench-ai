"use client";

import { useParams } from "next/navigation";

import { RagCollectionPage } from "@/features/rag/collection-page";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <RagCollectionPage key={id} id={decodeURIComponent(id)} />;
}
