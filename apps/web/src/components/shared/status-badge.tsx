import { Ban, CircleCheck, CircleDashed, CircleDot, CircleHelp, CircleMinus, CircleSlash, CircleX, Clock, Gavel, Loader, TriangleAlert } from "lucide-react";
import * as React from "react";

import { Badge, type BadgeVariant } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

interface StatusStyle {
  label: string;
  variant: BadgeVariant;
  icon: React.ComponentType<{ className?: string }>;
  spin?: boolean;
}

/** One vocabulary for every status in the product: runs, cells, metrics, reviews, jobs. */
const STATUS: Record<string, StatusStyle> = {
  // run / job state machine
  PENDING: { label: "Pending", variant: "neutral", icon: Clock },
  QUEUED: { label: "Queued", variant: "neutral", icon: Clock },
  RUNNING: { label: "Running", variant: "info", icon: Loader, spin: true },
  COMPLETED: { label: "Completed", variant: "success", icon: CircleCheck },
  PARTIALLY_COMPLETED: { label: "Partially completed", variant: "warning", icon: TriangleAlert },
  FAILED: { label: "Failed", variant: "danger", icon: CircleX },
  CANCELLED: { label: "Cancelled", variant: "neutral", icon: Ban },
  SKIPPED: { label: "Skipped", variant: "neutral", icon: CircleMinus },
  // metric result statuses
  OK: { label: "OK", variant: "success", icon: CircleCheck },
  UNSUPPORTED: { label: "Unsupported", variant: "neutral", icon: CircleSlash },
  MISSING_DATA: { label: "Missing data", variant: "warning", icon: CircleHelp },
  // sample outcomes
  PASSED: { label: "Passed", variant: "success", icon: CircleCheck },
  NOT_PASSED: { label: "Not passed", variant: "danger", icon: CircleX },
  NOT_SCORED: { label: "Not scored", variant: "neutral", icon: CircleDashed },
  // human review workflow
  OPEN: { label: "Open", variant: "info", icon: CircleDot },
  NEEDS_ADJUDICATION: { label: "Needs adjudication", variant: "warning", icon: Gavel },
  RESOLVED: { label: "Resolved", variant: "success", icon: CircleCheck },
  INVALID: { label: "Invalid", variant: "neutral", icon: CircleSlash },
  // validation levels
  ERROR: { label: "Error", variant: "danger", icon: CircleX },
  WARNING: { label: "Warning", variant: "warning", icon: TriangleAlert },
  INFO: { label: "Info", variant: "info", icon: CircleDot },
};

export function statusStyle(status: string | null | undefined): StatusStyle {
  const key = (status ?? "").toUpperCase();
  return STATUS[key] ?? { label: status ? status.replace(/_/g, " ").toLowerCase() : "unknown", variant: "outline", icon: CircleHelp };
}

/** Status pill with icon + label (never colour alone). Unknown statuses render verbatim. */
export function StatusBadge({ status, label, className }: { status: string | null | undefined; label?: string; className?: string }) {
  const s = statusStyle(status);
  const Icon = s.icon;
  return (
    <Badge variant={s.variant} className={className} data-status={status ?? "unknown"}>
      <Icon className={cn(s.spin && "animate-spin [animation-duration:1.6s]")} aria-hidden />
      {label ?? s.label}
    </Badge>
  );
}

/** passed: true → Passed, false → Not passed, null → Not scored (never shown as a failure). */
export function PassBadge({ passed, className }: { passed: boolean | null | undefined; className?: string }) {
  return <StatusBadge className={className} status={passed === true ? "PASSED" : passed === false ? "NOT_PASSED" : "NOT_SCORED"} />;
}
