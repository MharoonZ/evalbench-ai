import { readFileSync } from "node:fs";

import { expect, test } from "@playwright/test";

import { API, createDataset, createFinishedRun, createTask, ensureSandbox, SAMPLES, uid, useSandbox, type Sandbox } from "./helpers";

let sandbox: Sandbox;
test.beforeAll(async ({ request }) => {
  sandbox = await ensureSandbox(request);
});
test.beforeEach(async ({ page }) => {
  await useSandbox(page, sandbox);
});

test("evaluation wizard creates a run that progresses to completion; results, trace and reports can be inspected", async ({ page, request }) => {
  const name = uid("e2e-run");
  const dataset = await createDataset(request, sandbox, `${name}-data`);

  await page.goto("/runs/new");
  const wizard = page.getByTestId("run-wizard");

  // step 1 — dataset + version
  await wizard.getByLabel(/^Dataset/).selectOption({ label: `${dataset.name} (synthetic)` });
  await expect(wizard.getByText(`${SAMPLES.length}`, { exact: true }).first()).toBeVisible();
  await page.getByTestId("wizard-next").click();

  // step 2 — create a task with two scorers
  await wizard.getByRole("button", { name: "Create new task" }).click();
  const taskForm = wizard.getByRole("form", { name: "Create evaluation task" });
  await taskForm.getByLabel(/^Task name/).fill(`${name}-task`);
  await taskForm.getByLabel(/^Prompt template/).fill("Question: {input}");
  await taskForm.getByTestId("scorer-pick").selectOption("normalized_exact_match");
  await taskForm.getByRole("button", { name: "Add", exact: true }).click();
  await taskForm.getByTestId("scorer-pick").selectOption("token_f1");
  await taskForm.getByRole("button", { name: "Add", exact: true }).click();
  await taskForm.getByLabel(/^Weight/).first().fill("2");
  await taskForm.getByLabel(/^Primary metric/).selectOption("normalized_exact_match");
  await taskForm.getByRole("button", { name: "Create task" }).click();
  await expect(wizard.getByTestId("task-summary")).toContainText(`${name}-task`);
  await expect(wizard.getByTestId("task-summary")).toContainText("Question: {input}");
  await page.getByTestId("wizard-next").click();

  // step 3 — models (validation: at least one)
  await page.getByTestId("wizard-next").click();
  await expect(wizard.getByText("Select at least one model")).toBeVisible();
  await wizard.getByLabel("mock-strong", { exact: false }).check();
  await wizard.getByLabel("mock-weak", { exact: false }).check();
  await page.getByTestId("wizard-next").click();

  // step 4 — settings
  await wizard.getByLabel(/^Run name/).fill(name);
  await wizard.getByLabel(/^Seed/).fill("11");
  await wizard.getByLabel(/^Per-sample retries/).fill("9");
  await page.getByTestId("wizard-next").click();
  await expect(wizard.getByText("Per-sample retries must be at most 5")).toBeVisible();
  await wizard.getByLabel(/^Per-sample retries/).fill("1");
  await page.getByTestId("wizard-next").click();

  // step 5 — review and create
  const review = page.getByTestId("wizard-review");
  await expect(review).toContainText(name);
  await expect(review).toContainText(`2 × ${SAMPLES.length} = ${2 * SAMPLES.length}`);
  await expect(review).toContainText("Idempotency-Key");
  await page.getByTestId("wizard-create").click();

  // run detail — live progress until the run is terminal
  await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
  await expect(page.getByRole("heading", { name })).toBeVisible();
  const progress = page.getByTestId("run-progress");
  await expect(progress).toHaveAttribute("data-status", "COMPLETED", { timeout: 60_000 });
  await expect(progress).toContainText(`${2 * SAMPLES.length} / ${2 * SAMPLES.length} cells processed`);
  await expect(page.locator('[data-provenance="mock"]').first()).toBeVisible();

  // action buttons explain themselves once the run is complete
  await expect(page.getByTestId("cancel-run")).toBeDisabled();
  await expect(page.getByTestId("retry-run")).toBeDisabled();
  await expect(page.getByTestId("retry-run")).toHaveAccessibleName(/nothing to resume/);

  // summary: one card per model and an aggregate table with CIs
  await expect(page.getByTestId("model-card")).toHaveCount(2);
  const table = page.getByTestId("metrics-table");
  await expect(table.locator('[data-metric="normalized_exact_match"][data-model="mock-strong"]')).toContainText(/\d\.\d{3}/);
  await expect(table.locator('[data-metric="normalized_exact_match"][data-model="mock-strong"]')).toContainText("n=6");

  // reproducibility: checksum, snapshot and manifest
  await page.getByRole("tab", { name: "Reproducibility" }).click();
  const repro = page.getByTestId("reproducibility");
  await expect(repro).toContainText("Config checksum");
  const snapshot = repro.getByRole("group", { name: "Configuration snapshot" });
  await expect(snapshot).toContainText("dataset_fingerprint");
  await snapshot.getByRole("button", { name: /^task:/ }).click();
  await expect(snapshot).toContainText("prompt_template");
  await expect(repro.getByRole("group", { name: "Run manifest" })).toContainText("manifest_version");

  // samples: filter by model, open a cell
  await page.getByRole("tab", { name: /Samples/ }).click();
  await page.getByTestId("filter-model").selectOption("mock-strong");
  const rows = page.getByRole("table", { name: "Sample-level results" }).locator("tbody tr");
  await expect(rows).toHaveCount(SAMPLES.length);
  await rows.first().getByRole("link").click();

  // sample inspection: prompt, output, metric statuses, trace
  await expect(page).toHaveURL(/\/samples\/[0-9a-f-]{36}$/);
  await expect(page.getByTestId("rendered-prompt")).toContainText("Question: ");
  await expect(page.getByTestId("metric-result")).toHaveCount(2);
  await expect(page.locator('[data-testid="metric-result"][data-metric="token_f1"]')).toHaveAttribute("data-status", "OK");
  const trace = page.getByTestId("trace-viewer");
  await expect(trace.locator("li[data-trace-type]")).toHaveCount(4); // prompt, model_call, 2 scorers
  await trace.locator('li[data-trace-type="model_call"] button').first().click();
  await expect(trace.locator('li[data-trace-type="model_call"]')).toContainText("tokens_estimated");
  await expect(page.locator('[data-provenance="estimated"]').first()).toBeVisible();

  // the same sample for the other model
  await page.getByTestId("other-model-link").click();
  await expect(page.getByRole("heading", { name: /Sample/ })).toBeVisible();
  await expect(page.locator("header").getByText("mock-weak").first()).toBeVisible();
});

test("report export downloads real files and explains an unavailable PDF renderer", async ({ page, request }) => {
  const run = await createFinishedRun(request, sandbox, uid("e2e-report"));
  await page.goto(`/runs/${run.id}`);
  await page.getByRole("tab", { name: "Export" }).click();

  const jsonDownload = page.waitForEvent("download");
  await page.getByTestId("report-json").click();
  const file = await jsonDownload;
  expect(file.suggestedFilename()).toBe(`evalbench-run-${run.id}.json`);
  const body = JSON.parse(readFileSync(await file.path(), "utf8")) as Record<string, unknown>;
  expect(JSON.stringify(body)).toContain(run.id);

  const csvDownload = page.waitForEvent("download");
  await page.getByTestId("report-csv").click();
  expect((await csvDownload).suggestedFilename()).toBe(`evalbench-run-${run.id}.csv`);

  const logDownload = page.waitForEvent("download");
  await page.getByTestId("download-log").click();
  expect((await logDownload).suggestedFilename()).toBe(`evalbench-run-${run.id}-log.jsonl`);

  // PDF is optional on the server: either it downloads, or the server's explanation is shown (never hidden)
  const pdf = page.getByTestId("report-pdf");
  await expect(pdf).toBeEnabled();
  const maybeDownload = page.waitForEvent("download", { timeout: 15_000 }).catch(() => null);
  await pdf.click();
  const outcome = await Promise.race([maybeDownload.then((d) => (d ? "downloaded" : "none")), page.getByTestId("unavailable-pdf").waitFor({ timeout: 15_000 }).then(() => "explained")]);
  expect(["downloaded", "explained"]).toContain(outcome);
  if (outcome === "explained") await expect(page.getByTestId("unavailable-pdf")).toContainText(/pdf/i);

  // the report index lists the run and exports from there too
  await page.goto("/reports");
  const row = page.getByRole("row").filter({ hasText: run.id });
  await expect(row).toBeVisible();
  await row.getByTestId("export-menu").click();
  const mdDownload = page.waitForEvent("download");
  await page.getByTestId("export-md").click();
  expect((await mdDownload).suggestedFilename()).toBe(`evalbench-run-${run.id}.md`);
});

test("model comparison shows paired statistics, outcome breakdown and side-by-side samples", async ({ page, request }) => {
  const run = await createFinishedRun(request, sandbox, uid("e2e-compare"));
  await page.goto(`/compare?mode=models&run=${run.id}`);
  const cmp = page.getByTestId("comparison");
  await expect(cmp.getByTestId("label-a")).toHaveText("mock-strong");
  await expect(cmp.getByTestId("label-b")).toHaveText("mock-weak");
  await expect(cmp.getByTestId("compare-stats").locator('tr[data-metric="normalized_exact_match"]')).toContainText(/[+-]?\d\.\d{3}/);
  await expect(cmp.getByTestId("compare-stats").locator("[data-verdict]").first()).toBeVisible();
  await expect(cmp.getByTestId("outcome-breakdown")).toContainText("Both pass");
  await expect(cmp.getByTestId("compare-samples").locator("li[data-outcome]")).toHaveCount(SAMPLES.length);

  // swapping A and B flips the labels (and therefore the sign of every delta)
  await page.getByRole("button", { name: "Swap A ↔ B" }).click();
  await expect(cmp.getByTestId("label-a")).toHaveText("mock-weak");
});

test("live progress streams over SSE; a running run can be cancelled and then resumed", async ({ page, request }) => {
  // mock-flaky retries with back-off, so 60 sequential cells take several seconds: long enough to watch
  const name = uid("e2e-live");
  const samples = Array.from({ length: 60 }, (_, i) => ({ id: `s${i}`, input: `Compute ${i} + 1. Answer with the number only.`, expected_output: String(i + 1) }));
  const dataset = (await (await request.post(`${API}/datasets`, { data: { project_id: sandbox.projectId, name: `${name}-data`, is_synthetic: true, samples } })).json()) as { id: string };
  const task = await createTask(request, sandbox, `${name}-task`);
  const res = await request.post(`${API}/runs`, { data: { project_id: sandbox.projectId, name, task_id: task.id, dataset_id: dataset.id, model_config_ids: [sandbox.models["mock-flaky"]], concurrency: 1 } });
  expect(res.ok()).toBeTruthy();
  const run = (await res.json()) as { id: string };

  await page.goto(`/runs/${run.id}`);
  const progress = page.getByTestId("run-progress");
  await expect(progress).toHaveAttribute("data-status", "RUNNING");
  await expect(page.getByTestId("progress-transport")).toHaveAttribute("data-transport", "sse");
  const first = await progress.getByRole("progressbar").getAttribute("aria-valuenow");
  await expect.poll(async () => Number(await progress.getByRole("progressbar").getAttribute("aria-valuenow")), { timeout: 20_000 }).toBeGreaterThan(Number(first));

  // while running: retry explains why it is disabled, cancel works
  await expect(page.getByTestId("retry-run")).toBeDisabled();
  await expect(page.getByTestId("retry-run")).toHaveAccessibleName(/Cancel it first/);
  await page.getByTestId("cancel-run").click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Cancel run" }).click();
  await expect(progress).toHaveAttribute("data-status", "CANCELLED", { timeout: 30_000 });
  await expect(page.getByTestId("cancel-run")).toBeDisabled();

  // resume: only missing / failed cells run again, until the run is terminal
  await expect(page.getByTestId("retry-run")).toBeEnabled();
  await page.getByTestId("retry-run").click();
  await expect(progress).toHaveAttribute("data-status", /^(COMPLETED|PARTIALLY_COMPLETED)$/, { timeout: 60_000 });
  await expect(progress).toContainText("60 / 60 cells processed");
});
