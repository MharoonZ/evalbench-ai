import type { Metadata } from "next";

import { LabPlaceholder } from "@/features/labs/lab-placeholder";

export const metadata: Metadata = { title: "Fine-Tuning" };

export default function Page() {
  return (
    <LabPlaceholder
      spec={{
        title: "Fine-Tuning",
        description: "Track fine-tuning runs and evaluate checkpoints against the base model on the same datasets.",
        apiPrefixes: ["/finetuning", "/fine-tuning", "/training"],
        planned: [
          "Training runs with configuration (base model, LoRA / full fine-tune, hyper-parameters) and live status",
          "Loss and evaluation curves per step, taken from logged training metrics",
          "Checkpoints with their evaluation results and before / after comparison against the base model",
          "Hardware used, with an explicit explanation when a GPU-only path is unavailable on this host",
          "Links from preference datasets exported in Human Review to the runs trained on them",
        ],
      }}
    />
  );
}
