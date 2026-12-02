import * as React from "react";

import { cn } from "@/lib/utils";

import { Label } from "./label";

/**
 * Labelled form field with hint and error text wired up through aria-describedby.
 * The single child receives `id`, `aria-invalid` and `aria-describedby`.
 */
export function Field({
  label,
  hint,
  error,
  required,
  children,
  className,
  id: idProp,
  badge,
}: {
  label: React.ReactNode;
  hint?: React.ReactNode;
  error?: string | null;
  required?: boolean;
  children: React.ReactElement<{ id?: string; "aria-invalid"?: boolean; "aria-describedby"?: string }>;
  className?: string;
  id?: string;
  badge?: React.ReactNode;
}) {
  const auto = React.useId();
  const id = idProp ?? children.props.id ?? auto;
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [error ? errorId : null, hint ? hintId : null].filter(Boolean).join(" ") || undefined;
  return (
    <div className={cn("flex flex-col gap-1.5", className)}>
      <div className="flex items-center gap-1.5">
        <Label htmlFor={id}>
          {label}
          {required ? <span className="text-danger" aria-hidden> *</span> : null}
        </Label>
        {badge}
      </div>
      {React.cloneElement(children, { id, "aria-invalid": error ? true : undefined, "aria-describedby": describedBy })}
      {error ? (
        <p id={errorId} role="alert" className="text-xs text-danger">
          {error}
        </p>
      ) : null}
      {hint ? (
        <p id={hintId} className="text-xs leading-relaxed text-muted-foreground">
          {hint}
        </p>
      ) : null}
    </div>
  );
}

export function FormSection({ title, description, children, className }: { title: string; description?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <fieldset className={cn("grid gap-4 border-t border-border py-5 first:border-t-0 first:pt-0 md:grid-cols-[220px_minmax(0,1fr)] md:gap-8", className)}>
      <div>
        <legend className="float-left text-sm font-semibold">{title}</legend>
        {description ? <p className="clear-both pt-1 text-xs leading-relaxed text-muted-foreground">{description}</p> : null}
      </div>
      <div className="grid gap-4">{children}</div>
    </fieldset>
  );
}
