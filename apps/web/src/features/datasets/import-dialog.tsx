"use client";

import { FileUp, Loader, Upload } from "lucide-react";
import * as React from "react";

import { Mono, TextBlock } from "@/components/shared/misc";
import { StatusBadge } from "@/components/shared/status-badge";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input, Select, Textarea } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { api, errorMessage, flattenDetails } from "@/lib/api/client";
import { useApiMutation, useDatasets } from "@/lib/api/hooks";
import type { DatasetDetail, DatasetValidation } from "@/lib/api/types";
import { formatBytes, formatPercent } from "@/lib/format";

export function CoverageBars({ coverage }: { coverage: Record<string, number> }) {
  return (
    <ul className="grid gap-x-6 gap-y-2 sm:grid-cols-2" aria-label="Field coverage">
      {Object.entries(coverage).map(([field, v]) => (
        <li key={field} className="text-xs">
          <div className="mb-1 flex justify-between gap-2">
            <span className="font-mono">{field}</span>
            <span className="font-mono text-muted-foreground tabular">{formatPercent(v, 0)}</span>
          </div>
          <Progress value={v * 100} label={`${field} coverage`} />
        </li>
      ))}
    </ul>
  );
}

export function CountChips({ counts, empty = "none" }: { counts: Record<string, number> | undefined; empty?: string }) {
  const entries = Object.entries(counts ?? {});
  if (entries.length === 0) return <span className="text-xs text-subtle-foreground">{empty}</span>;
  return (
    <span className="flex flex-wrap gap-1">
      {entries.map(([k, n]) => (
        <Badge key={k} variant="neutral">
          {k} <span className="font-mono tabular">{n}</span>
        </Badge>
      ))}
    </span>
  );
}

/**
 * Import flow: choose a CSV / JSON / JSONL file → the server validates it without storing anything
 * (POST /datasets/validate) → review issues, coverage, fingerprint and a preview → import as a new
 * dataset or as the next version of an existing one.
 */
export function ImportDatasetDialog({ open, onOpenChange, projectId, targetDataset, onImported }: { open: boolean; onOpenChange: (o: boolean) => void; projectId: string; targetDataset?: { id: string; name: string } | null; onImported?: (d: DatasetDetail) => void }) {
  const datasets = useDatasets(projectId);
  const [file, setFile] = React.useState<File | null>(null);
  const [mode, setMode] = React.useState<"new" | "version">(targetDataset ? "version" : "new");
  const [datasetId, setDatasetId] = React.useState(targetDataset?.id ?? "");
  const [name, setName] = React.useState("");
  const [description, setDescription] = React.useState("");
  const [synthetic, setSynthetic] = React.useState(false);
  const [changelog, setChangelog] = React.useState("");

  const validate = useApiMutation(
    (f: File) => {
      const fd = new FormData();
      fd.append("file", f);
      return api<DatasetValidation>("/datasets/validate", { method: "POST", body: fd });
    },
    { toastError: false },
  );
  const importer = useApiMutation(
    () => {
      const fd = new FormData();
      fd.append("file", file as File);
      fd.append("project_id", projectId);
      if (mode === "version") fd.append("dataset_id", datasetId);
      else {
        fd.append("name", name.trim());
        fd.append("description", description);
        fd.append("is_synthetic", String(synthetic));
      }
      if (changelog.trim()) fd.append("changelog", changelog.trim());
      return api<DatasetDetail>("/datasets/import", { method: "POST", body: fd });
    },
    {
      invalidate: [["datasets"], ["overview"]],
      toastError: false,
      successMessage: (d) => `Imported "${d.name}" as version ${d.latest_version}`,
      onSuccess: (d) => {
        onImported?.(d);
        onOpenChange(false);
      },
    },
  );

  const onFile = (f: File | null) => {
    setFile(f);
    importer.reset();
    validate.reset();
    if (f) {
      if (!name) setName(f.name.replace(/\.[^.]+$/, ""));
      validate.mutate(f);
    }
  };

  const v = validate.data;
  const report = v?.report;
  const errors = report?.issues.filter((i) => i.level === "error") ?? [];
  const blocked = !file
    ? "Choose a file first."
    : validate.isPending
      ? "Waiting for validation…"
      : validate.error
        ? "The file could not be validated."
        : !v?.valid
          ? "Fix the validation errors in the file and upload it again. Invalid datasets cannot be imported."
          : mode === "new" && !name.trim()
            ? "Enter a dataset name."
            : mode === "version" && !datasetId
              ? "Choose the dataset to add a version to."
              : null;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="lg">
        <DialogHeader>
          <DialogTitle>{targetDataset ? `Import a new version of “${targetDataset.name}”` : "Import dataset"}</DialogTitle>
          <DialogDescription>CSV, JSON (array) or JSONL with at least <code className="font-mono">id</code> and <code className="font-mono">input</code>. The file is validated on the server before anything is stored.</DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-5">
          <div>
            <Label htmlFor="dataset-file">File</Label>
            <div className="mt-1.5 flex flex-wrap items-center gap-3">
              <Input id="dataset-file" type="file" accept=".csv,.json,.jsonl,text/csv,application/json" className="max-w-sm cursor-pointer py-1" onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
              {file ? (
                <span className="text-xs text-muted-foreground">
                  {file.name} · {formatBytes(file.size)}
                </span>
              ) : null}
            </div>
          </div>

          {validate.isPending ? (
            <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
              <Loader className="size-4 animate-spin" /> Validating on the server…
            </p>
          ) : null}
          {validate.error ? (
            <Alert tone="danger" title="Validation request failed">
              {errorMessage(validate.error)}
            </Alert>
          ) : null}

          {v ? (
            <section aria-label="Validation result" className="space-y-4" data-testid="validation-result" data-valid={v.valid}>
              <div className="flex flex-wrap items-center gap-2">
                <StatusBadge status={v.valid ? "OK" : "ERROR"} label={v.valid ? "Valid" : "Invalid"} />
                <Badge variant="outline">format: {v.format}</Badge>
                {report ? <Badge variant="outline">{report.sample_count} samples</Badge> : null}
                {v.fingerprint ? (
                  <span className="flex items-center gap-1 text-xs text-muted-foreground">
                    fingerprint <Mono value={v.fingerprint} truncate={16} />
                  </span>
                ) : null}
              </div>
              {v.message ? (
                <Alert tone="danger" title="The file could not be parsed">
                  {v.message}
                  {v.parse_errors?.length ? (
                    <ul className="mt-1 list-disc pl-4">
                      {flattenDetails(v.parse_errors).slice(0, 20).map((l, i) => (
                        <li key={i}>{l}</li>
                      ))}
                    </ul>
                  ) : null}
                </Alert>
              ) : null}
              {report ? (
                <>
                  <div>
                    <h3 className="mb-1.5 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Issues ({report.issues.length})</h3>
                    {report.issues.length === 0 ? (
                      <p className="text-sm text-muted-foreground">No issues found.</p>
                    ) : (
                      <ul className="space-y-1.5" data-testid="validation-issues">
                        {report.issues.map((i, k) => (
                          <li key={k} className="flex items-start gap-2 text-sm">
                            <StatusBadge status={i.level} className="mt-px" />
                            <span className="min-w-0">
                              {i.message} <code className="font-mono text-2xs text-subtle-foreground">{i.code}</code>
                              {i.sample_ids?.length ? <span className="block font-mono text-xs text-muted-foreground">ids: {i.sample_ids.slice(0, 12).join(", ")}{i.sample_ids.length > 12 ? ` … +${i.sample_ids.length - 12}` : ""}</span> : null}
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                  <div>
                    <h3 className="mb-1.5 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Field coverage</h3>
                    <CoverageBars coverage={report.field_coverage} />
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <h3 className="mb-1.5 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Categories</h3>
                      <CountChips counts={report.categories} />
                    </div>
                    <div>
                      <h3 className="mb-1.5 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Difficulties</h3>
                      <CountChips counts={report.difficulties} />
                    </div>
                  </div>
                </>
              ) : null}
              {v.preview?.length ? (
                <div>
                  <h3 className="mb-1.5 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Preview (first {v.preview.length} of {report?.sample_count ?? v.preview.length})</h3>
                  <div className="scrollbar-thin overflow-x-auto rounded-md border border-border">
                    <table className="w-full text-xs" data-testid="validation-preview">
                      <thead>
                        <tr className="border-b border-border bg-surface-2/60 text-left text-muted-foreground">
                          <th scope="col" className="px-2 py-1.5 font-semibold">id</th>
                          <th scope="col" className="px-2 py-1.5 font-semibold">input</th>
                          <th scope="col" className="px-2 py-1.5 font-semibold">expected_output</th>
                          <th scope="col" className="px-2 py-1.5 font-semibold">category</th>
                        </tr>
                      </thead>
                      <tbody>
                        {v.preview.map((s, i) => (
                          <tr key={i} className="border-b border-border align-top last:border-0">
                            <td className="px-2 py-1.5 font-mono whitespace-nowrap">{s.id}</td>
                            <td className="max-w-xs px-2 py-1.5">{s.input ? <span className="line-clamp-2">{s.input}</span> : <span className="text-danger">(empty)</span>}</td>
                            <td className="max-w-[12rem] px-2 py-1.5">{s.expected_output ?? <span className="text-subtle-foreground">n/a</span>}</td>
                            <td className="px-2 py-1.5">{s.category ?? <span className="text-subtle-foreground">n/a</span>}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : null}
            </section>
          ) : null}

          {v?.valid ? (
            <fieldset className="space-y-3 border-t border-border pt-4">
              <legend className="float-left mb-2 text-sm font-semibold">Import as</legend>
              <div className="clear-both flex flex-wrap gap-4" role="radiogroup" aria-label="Import target">
                <label className="flex items-center gap-2 text-sm">
                  <input type="radio" name="import-mode" className="accent-[var(--accent)]" checked={mode === "new"} onChange={() => setMode("new")} disabled={!!targetDataset} /> New dataset
                </label>
                <label className="flex items-center gap-2 text-sm">
                  <input type="radio" name="import-mode" className="accent-[var(--accent)]" checked={mode === "version"} onChange={() => setMode("version")} /> New version of an existing dataset
                </label>
              </div>
              {mode === "new" ? (
                <div className="grid gap-3 sm:grid-cols-2">
                  <Field label="Dataset name" required>
                    <Input value={name} onChange={(e) => setName(e.target.value)} maxLength={200} autoComplete="off" />
                  </Field>
                  <Field label="Description">
                    <Input value={description} onChange={(e) => setDescription(e.target.value)} />
                  </Field>
                  <div className="flex items-start gap-2 sm:col-span-2">
                    <Checkbox id="is-synthetic" checked={synthetic} onCheckedChange={(c) => setSynthetic(c === true)} className="mt-0.5" />
                    <div>
                      <Label htmlFor="is-synthetic">This data is synthetic</Label>
                      <p className="text-xs text-muted-foreground">Synthetic datasets are badged everywhere so generated data is never mistaken for real-world data.</p>
                    </div>
                  </div>
                </div>
              ) : (
                <Field label="Dataset" required hint="The file becomes the next immutable version. Existing versions and the runs that used them are untouched.">
                  <Select value={datasetId} onChange={(e) => setDatasetId(e.target.value)} disabled={!!targetDataset}>
                    <option value="">Select a dataset…</option>
                    {(datasets.data?.items ?? []).map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.name} (latest v{d.latest_version})
                      </option>
                    ))}
                  </Select>
                </Field>
              )}
              <Field label="Changelog" hint="Optional note stored with the version. Defaults to “imported from <file>”.">
                <Textarea rows={2} value={changelog} onChange={(e) => setChangelog(e.target.value)} />
              </Field>
            </fieldset>
          ) : null}

          {v && !v.valid && errors.length === 0 && !v.message ? <TextBlock>{JSON.stringify(v, null, 2)}</TextBlock> : null}

          {importer.error ? (
            <Alert tone={importer.error.status === 409 ? "warning" : "danger"} title={importer.error.status === 409 ? "Nothing was imported" : "Import failed"}>
              {errorMessage(importer.error)}
              {importer.error.detailLines.length && importer.error.status !== 409 ? (
                <ul className="mt-1 list-disc pl-4">
                  {importer.error.detailLines.slice(0, 10).map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              ) : null}
            </Alert>
          ) : null}
        </DialogBody>
        <DialogFooter>
          {blocked && file ? <p className="mr-auto max-w-md text-xs text-muted-foreground">{blocked}</p> : null}
          <Button variant="secondary" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button disabled={!!blocked || importer.isPending} onClick={() => importer.mutate()}>
            {importer.isPending ? <Loader className="animate-spin" /> : <Upload />}
            {mode === "version" ? "Import as new version" : "Import dataset"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function ImportButton({ projectId, targetDataset, onImported, label }: { projectId: string; targetDataset?: { id: string; name: string } | null; onImported?: (d: DatasetDetail) => void; label?: string }) {
  const [open, setOpen] = React.useState(false);
  return (
    <>
      <Button variant={targetDataset ? "secondary" : "default"} onClick={() => setOpen(true)}>
        <FileUp /> {label ?? (targetDataset ? "Import new version" : "Import dataset")}
      </Button>
      {/* mounted only while open, so every import starts from a clean state */}
      {open ? <ImportDatasetDialog open onOpenChange={setOpen} projectId={projectId} targetDataset={targetDataset} onImported={onImported} /> : null}
    </>
  );
}

