import type { Metadata } from "next";

import { LabPlaceholder } from "@/features/labs/lab-placeholder";

export const metadata: Metadata = { title: "RAG Laboratory" };

export default function Page() {
  return (
    <LabPlaceholder
      spec={{
        title: "RAG Laboratory",
        description: "Measure retrieval and grounded generation: chunking, embedding and retriever configurations compared on the same queries.",
        apiPrefixes: ["/rag"],
        planned: [
          "Document collections with chunking statistics and index status",
          "Experiments comparing retriever configurations on recall@k, precision@k, MRR and nDCG",
          "Per-query results: retrieved chunks with scores, ground-truth evidence hits and misses",
          "Answer-level faithfulness and hallucination metrics, labelled as model-based estimates",
          "Latency and cost per pipeline stage",
        ],
      }}
    />
  );
}
