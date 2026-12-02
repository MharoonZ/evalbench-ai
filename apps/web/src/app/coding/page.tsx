import type { Metadata } from "next";

import { LabPlaceholder } from "@/features/labs/lab-placeholder";

export const metadata: Metadata = { title: "Coding Agents" };

export default function Page() {
  return (
    <LabPlaceholder
      spec={{
        title: "Coding Agents",
        description: "Evaluate coding agents on pinned repository snapshots with held-out tests in a network-isolated sandbox.",
        apiPrefixes: ["/coding", "/coding-tasks", "/agents"],
        planned: [
          "Coding tasks with their repository snapshot, problem statement and held-out test suites",
          "Agent attempts with status, final unified diff (CodeDiffViewer), changed files and static-analysis findings",
          "Per-suite test results and pass rates, with failed / errored tests listed individually",
          "Tool-call traces of each attempt (TraceViewer) and sandbox execution logs",
          "Side-by-side comparison of two attempts and a hand-off to blind human review",
        ],
      }}
    />
  );
}
