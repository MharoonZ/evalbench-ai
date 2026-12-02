import { AlertTriangle, CircleAlert, CircleCheck, Info } from "lucide-react";
import * as React from "react";

import { cn } from "@/lib/utils";

const tones = {
  info: { cls: "border-info/25 bg-info-soft/60", icon: Info, iconCls: "text-info" },
  success: { cls: "border-success/25 bg-success-soft/60", icon: CircleCheck, iconCls: "text-success" },
  warning: { cls: "border-warning/30 bg-warning-soft/60", icon: AlertTriangle, iconCls: "text-warning" },
  danger: { cls: "border-danger/30 bg-danger-soft/60", icon: CircleAlert, iconCls: "text-danger" },
  neutral: { cls: "border-border bg-surface-2/60", icon: Info, iconCls: "text-muted-foreground" },
} as const;

/** Inline callout. Status is conveyed by icon + text, never by colour alone. */
function Alert({ tone = "info", title, children, className, action }: { tone?: keyof typeof tones; title?: React.ReactNode; children?: React.ReactNode; className?: string; action?: React.ReactNode }) {
  const t = tones[tone];
  const Icon = t.icon;
  return (
    <div role={tone === "danger" ? "alert" : "note"} className={cn("flex gap-2.5 rounded-lg border px-3 py-2.5 text-sm", t.cls, className)}>
      <Icon className={cn("mt-0.5 size-4 shrink-0", t.iconCls)} aria-hidden />
      <div className="min-w-0 flex-1 space-y-0.5">
        {title ? <p className="font-medium">{title}</p> : null}
        {children ? <div className="text-[13px] leading-relaxed text-muted-foreground [&_code]:rounded [&_code]:bg-surface-3/70 [&_code]:px-1 [&_code]:text-xs [&_code]:text-foreground">{children}</div> : null}
      </div>
      {action ? <div className="shrink-0">{action}</div> : null}
    </div>
  );
}

export { Alert };
