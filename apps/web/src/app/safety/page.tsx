import type { Metadata } from "next";

import { LabPlaceholder } from "@/features/labs/lab-placeholder";

export const metadata: Metadata = { title: "AI Safety" };

export default function Page() {
  return (
    <LabPlaceholder
      spec={{
        title: "AI Safety",
        description: "Safety evaluations: refusal behaviour, prompt-injection resistance and policy compliance, with findings that can be audited.",
        apiPrefixes: ["/safety"],
        planned: [
          "Safety evaluation jobs per model and test suite, with live status",
          "Findings grouped by category and severity, each with the prompt, the response and the rule that fired",
          "Attack-success and refusal rates with counts of failed or unsupported checks shown separately",
          "Judge-based findings labelled as model-based estimates",
          "Exportable finding reports",
        ],
      }}
    />
  );
}
