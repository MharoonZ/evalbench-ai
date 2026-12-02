"use client";

import { useParams } from "next/navigation";

import { FinetuningRunPage } from "@/features/finetuning/run-detail";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <FinetuningRunPage key={id} id={decodeURIComponent(id)} />;
}
