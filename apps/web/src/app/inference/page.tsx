import type { Metadata } from "next";

import { LabPlaceholder } from "@/features/labs/lab-placeholder";

export const metadata: Metadata = { title: "Inference Benchmarks" };

export default function Page() {
  return (
    <LabPlaceholder
      spec={{
        title: "Inference Benchmarks",
        description: "Load-test model endpoints: latency percentiles, time to first token, throughput and error rates under controlled concurrency.",
        apiPrefixes: ["/inference"],
        planned: [
          "Benchmark jobs with live status (job polling), cancel and delete",
          "Latency distribution (p50 / p95 / p99), time to first token and tokens per second",
          "Concurrency sweeps showing throughput against latency",
          "Precision / quantization comparisons where the hardware supports them, with GPU metrics shown as n/a on CPU-only hosts",
          "Per-request log export",
        ],
      }}
    />
  );
}
