"use client";

import { Bot, FlaskConical, Scale, Sigma } from "lucide-react";
import * as React from "react";

import { Badge } from "@/components/ui/badge";
import { Tooltip } from "@/components/ui/tooltip";

/**
 * Provenance badges. The UI must never let simulated data pass as real results:
 * render one of these wherever a mock model, a synthetic dataset or an estimate is displayed.
 */

export function MockBadge({ className, what = "model" }: { className?: string; what?: "model" | "run" | "judge" }) {
  const text = {
    model: "Mock provider: deterministic synthetic outputs, not a real model.",
    run: "This run used mock models. Its numbers demonstrate the pipeline, not model quality.",
    judge: "Mock judge: scores are synthetic and only demonstrate the judging pipeline.",
  }[what];
  return (
    <Tooltip content={text}>
      <Badge variant="warning" className={className} tabIndex={0} data-provenance="mock">
        <Bot aria-hidden /> Mock
      </Badge>
    </Tooltip>
  );
}

export function SyntheticBadge({ className, what = "dataset" }: { className?: string; what?: "dataset" | "review data" | "annotations" }) {
  return (
    <Tooltip content={`Synthetic ${what}: generated for demonstration, not collected from real users or reviewers.`}>
      <Badge variant="warning" className={className} tabIndex={0} data-provenance="synthetic">
        <FlaskConical aria-hidden /> Synthetic
      </Badge>
    </Tooltip>
  );
}

/** Marks numbers that are estimated rather than measured (e.g. token counts of mock models). */
export function EstimatedBadge({ className, reason = "Estimated, not reported by the provider (≈4 characters per token)." }: { className?: string; reason?: string }) {
  return (
    <Tooltip content={reason}>
      <Badge variant="outline" className={className} tabIndex={0} data-provenance="estimated">
        <Sigma aria-hidden /> Estimated
      </Badge>
    </Tooltip>
  );
}

/** Metric kind: judge metrics are always labelled as model-based estimates. */
export function MetricKindBadge({ kind, className, compact }: { kind: string | undefined | null; className?: string; compact?: boolean }) {
  if (kind !== "model_based") return compact ? null : <Badge variant="outline" className={className}>Deterministic</Badge>;
  return (
    <Tooltip content="Scored by an LLM judge. Treat the value as an estimate with its own error, not as a measurement.">
      <Badge variant="accent" className={className} tabIndex={0} data-kind="model_based">
        <Scale aria-hidden /> Model-based estimate
      </Badge>
    </Tooltip>
  );
}
