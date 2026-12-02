import type { Metadata } from "next";

import { RagPage } from "@/features/rag/rag-page";

export const metadata: Metadata = { title: "RAG Laboratory" };

export default function Page() {
  return <RagPage />;
}
