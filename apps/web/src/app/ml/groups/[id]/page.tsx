"use client";

import { useParams } from "next/navigation";

import { MlGroupPage } from "@/features/ml/group-page";

export default function Page() {
  const { id } = useParams<{ id: string }>();
  return <MlGroupPage key={id} id={decodeURIComponent(id)} />;
}
