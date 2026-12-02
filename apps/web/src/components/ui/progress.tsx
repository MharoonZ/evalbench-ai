import * as React from "react";

import { cn } from "@/lib/utils";

/** Determinate progress bar. `value` is 0–100; pass `label` for assistive technology. */
function Progress({ value, label, className, tone = "accent" }: { value: number; label: string; className?: string; tone?: "accent" | "success" | "warning" | "danger" }) {
  const pct = Math.max(0, Math.min(100, Number.isFinite(value) ? value : 0));
  const fill = { accent: "bg-accent", success: "bg-success-solid", warning: "bg-warning-solid", danger: "bg-danger-solid" }[tone];
  return (
    <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)} className={cn("h-1.5 w-full overflow-hidden rounded-full bg-surface-3", className)}>
      <div className={cn("h-full rounded-full transition-[width] duration-300", fill)} style={{ width: `${pct}%` }} />
    </div>
  );
}

export { Progress };
