import type { Metadata } from "next";

import { InferencePage } from "@/features/inference/inference-page";

export const metadata: Metadata = { title: "Inference Benchmarks" };

export default function Page() {
  return <InferencePage />;
}
