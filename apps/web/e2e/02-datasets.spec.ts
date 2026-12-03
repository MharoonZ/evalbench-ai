import { expect, test } from "@playwright/test";

import { ensureSandbox, samplesJsonl, SAMPLES, uid, useSandbox, type Sandbox } from "./helpers";

let sandbox: Sandbox;
test.beforeAll(async ({ request }) => {
  sandbox = await ensureSandbox(request);
});
test.beforeEach(async ({ page }) => {
  await useSandbox(page, sandbox);
});

test("dataset import: invalid file is explained and blocked, valid file is imported", async ({ page }) => {
  const name = uid("e2e-import");
  await page.goto("/datasets");
  await page.getByRole("button", { name: "Import dataset" }).first().click();
  const dialog = page.getByRole("dialog");

  // 1) a CSV with a duplicate id and an empty input → server-side issues, import disabled
  await dialog.locator("#dataset-file").setInputFiles({ name: "broken.csv", mimeType: "text/csv", buffer: Buffer.from("id,input,expected_output\na1,What is 2+2?,4\na1,Duplicate?,5\na3,,x\n") });
  await expect(dialog.getByTestId("validation-result")).toHaveAttribute("data-valid", "false");
  await expect(dialog.getByTestId("validation-issues")).toContainText("appears 2 times");
  await expect(dialog.getByRole("button", { name: /Import dataset/ })).toBeDisabled();

  // 2) a valid JSONL file → preview, coverage, fingerprint
  await dialog.locator("#dataset-file").setInputFiles({ name: `${name}.jsonl`, mimeType: "application/x-ndjson", buffer: Buffer.from(samplesJsonl()) });
  await expect(dialog.getByTestId("validation-result")).toHaveAttribute("data-valid", "true");
  await expect(dialog.getByTestId("validation-result")).toContainText(`${SAMPLES.length} samples`);
  await expect(dialog.getByTestId("validation-preview")).toContainText("cap-1");
  await dialog.getByLabel(/^Dataset name/).fill(name);
  await dialog.getByLabel("This data is synthetic").check();
  await dialog.getByRole("button", { name: "Import dataset" }).click();

  // lands on the dataset detail page with version 1
  await expect(page).toHaveURL(/\/datasets\/[0-9a-f-]{36}$/);
  await expect(page.getByRole("heading", { name })).toBeVisible();
  await expect(page.locator('[data-provenance="synthetic"]').first()).toBeVisible();
  await expect(page.getByTestId("version-select")).toContainText("v1 (latest)");
  await expect(page.getByRole("table", { name: /Samples of/ }).getByRole("row")).toHaveCount(SAMPLES.length + 1);

  // sample browser: search + category filter
  await page.getByLabel("Search samples").fill("Pellara");
  await expect(page.getByRole("table", { name: /Samples of/ }).getByRole("row")).toHaveCount(2);
  await page.getByLabel("Search samples").fill("");
  await page.getByLabel("Category", { exact: true }).selectOption("arithmetic");
  await expect(page.getByRole("table", { name: /Samples of/ }).getByRole("row")).toHaveCount(4);
});

test("dataset editor saves a new immutable version and reports the 409 'no changes' case", async ({ page, request }) => {
  const name = uid("e2e-edit");
  const res = await request.post(`${process.env.E2E_API_URL ?? "http://127.0.0.1:8000"}/api/v1/datasets`, { data: { project_id: sandbox.projectId, name, is_synthetic: true, samples: SAMPLES } });
  expect(res.ok()).toBeTruthy();
  const dataset = (await res.json()) as { id: string };

  await page.goto(`/datasets/${dataset.id}`);
  await page.getByRole("tab", { name: "Edit" }).click();
  await expect(page.getByText("Dataset versions are immutable")).toBeVisible();
  await expect(page.getByRole("button", { name: /Save as version 2/ })).toBeDisabled();

  // stage an edit that does not change anything → server answers 409, shown as an explanation
  await page.getByRole("button", { name: "Edit sample cap-1" }).click();
  await page.getByRole("button", { name: "Stage changes" }).click();
  await page.getByRole("button", { name: /Save as version 2/ }).click();
  await expect(page.getByText("No new version was created")).toBeVisible();
  await expect(page.getByTestId("save-version-card")).toContainText(/no changes/i);

  // a real change + a new sample + a deletion → version 2
  await page.getByRole("button", { name: "Edit sample cap-1" }).click();
  await page.getByRole("dialog").getByLabel(/^Expected output/).fill("Estrin City");
  await page.getByRole("dialog").getByLabel(/^Metadata/).fill('{"edited_by": "e2e"}');
  await page.getByRole("button", { name: "Stage changes" }).click();
  await page.getByRole("button", { name: "Add sample" }).click();
  await page.getByRole("dialog").getByLabel(/^Sample id/).fill("new-1");
  await page.getByRole("dialog").getByLabel(/^Input/).fill("Compute 2 + 2. Answer with the number only.");
  await page.getByRole("dialog").getByLabel(/^Expected output/).fill("4");
  await page.getByRole("button", { name: "Stage new sample" }).click();
  await page.getByRole("button", { name: "Delete sample unit-1" }).click();
  await page.getByLabel(/^Changelog/).fill("e2e: fix cap-1, add new-1, drop unit-1");
  await page.getByRole("button", { name: /Save as version 2/ }).click();

  await expect(page.getByTestId("version-select")).toContainText("v2 (latest)");
  await expect(page.getByRole("table", { name: /version 2/ })).toContainText("Estrin City");
  await expect(page.getByRole("table", { name: /version 2/ })).toContainText("new-1");

  // version history and diff
  await page.getByRole("tab", { name: /Versions/ }).click();
  await expect(page.getByRole("table", { name: "Version history" })).toContainText("e2e: fix cap-1, add new-1, drop unit-1");
  await page.getByRole("tab", { name: "Diff" }).click();
  const diff = page.getByTestId("dataset-diff");
  await expect(diff).toContainText("new-1");
  await expect(diff).toContainText("unit-1");
  await expect(diff).toContainText("cap-1");

  // export produces a real file
  const download = page.waitForEvent("download");
  await page.getByTestId("export-jsonl").click();
  expect((await download).suggestedFilename()).toBe(`${name}-v2.jsonl`);
});
