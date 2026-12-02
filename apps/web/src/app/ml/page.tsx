import type { Metadata } from "next";

import { LabPlaceholder } from "@/features/labs/lab-placeholder";

export const metadata: Metadata = { title: "ML Laboratory" };

export default function Page() {
  return (
    <LabPlaceholder
      spec={{
        title: "ML Laboratory",
        description: "Classical machine-learning experiments: cross-validated baselines, calibration and error analysis on tabular and text data.",
        apiPrefixes: ["/ml"],
        planned: [
          "Experiments with their dataset, estimator, hyper-parameters and seed",
          "Cross-validation scores with confidence intervals per metric",
          "Confusion matrices, calibration curves and per-class precision / recall",
          "Feature importance and learning curves",
          "Reproducibility manifest for every experiment",
        ],
      }}
    />
  );
}
