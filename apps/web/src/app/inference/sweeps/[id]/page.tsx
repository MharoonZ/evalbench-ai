"use client";

import { useParams } from "next/navigation";

import { SweepPage } from "@/features/inference/sweep-page";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <SweepPage key={id} id={decodeURIComponent(id)} />;
}
