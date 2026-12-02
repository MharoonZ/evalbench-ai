"use client";

import { FileInput } from "lucide-react";

import { StatusBadge } from "@/components/shared/status-badge";
import { Badge } from "@/components/ui/badge";
import { Tooltip } from "@/components/ui/tooltip";

/** `result_source`: "sandbox" results were executed by this server; anything else was imported and is unverified. */
export function SourceBadge({ source }: { source: string | null | undefined }) {
  if (!source || source === "sandbox") return null;
  return (
    <Tooltip content="Imported result: produced outside this server (e.g. a CI job) and stored as submitted. It was not re-executed here and is not verified.">
      <Badge variant="warning" tabIndex={0} data-provenance="imported">
        <FileInput aria-hidden /> Imported · unverified
      </Badge>
    </Tooltip>
  );
}

/** Attempt outcome: "evaluated" means tests ran; every other outcome explains why there are no scores. */
export function AttemptOutcome({ outcome, passed }: { outcome: string | null | undefined; passed: boolean | null | undefined }) {
  if (!outcome) return <span className="text-xs text-subtle-foreground">no outcome yet</span>;
  if (outcome === "evaluated") return passed === true ? <StatusBadge status="PASSED" label="Evaluated · passed" /> : passed === false ? <StatusBadge status="NOT_PASSED" label="Evaluated · not passed" /> : <StatusBadge status="OK" label="Evaluated" />;
  return <StatusBadge status="ERROR" label={outcome.replace(/_/g, " ")} />;
}

const TEST_STATUS: Record<string, string> = { passed: "PASSED", failed: "NOT_PASSED", error: "ERROR", skipped: "SKIPPED" };

export function TestOutcome({ outcome }: { outcome: string | null | undefined }) {
  if (!outcome) return <span className="text-xs text-subtle-foreground" title="This candidate has no result for the test (it did not run).">not run</span>;
  return <StatusBadge status={TEST_STATUS[outcome] ?? outcome} label={outcome} />;
}
