import { expect, test, type Page } from "@playwright/test";

import { actAs, API, createFinishedRun, ensureSandbox, ensureUser, uid, useSandbox, type Sandbox } from "./helpers";

const REVIEWERS = [
  { email: "e2e-reviewer-one@evalbench.test", name: "E2E Reviewer One" },
  { email: "e2e-reviewer-two@evalbench.test", name: "E2E Reviewer Two" },
] as const;
const ITEMS = 3;

let sandbox: Sandbox;
test.beforeAll(async ({ request }) => {
  sandbox = await ensureSandbox(request);
  for (const r of REVIEWERS) await ensureUser(request, r.email, r.name, "reviewer");
});

async function annotateCurrentItem(page: Page, preference: number, note: string) {
  const ws = page.getByTestId("review-workspace");
  await expect(ws.getByTestId("response-panel")).toHaveCount(2);
  await ws.getByTestId(`pref-${preference}`).click();
  const winner = preference <= 4 ? "1" : "2";
  for (const criterion of ["correctness", "instruction_following"]) {
    await ws.getByTestId(`criterion-${criterion}-${winner}`).click();
    await ws.getByLabel(new RegExp(`^Rationale for ${criterion === "correctness" ? "Correctness" : "Instruction following"}`)).fill(`${note}: Response ${winner} states the expected answer.`);
  }
  await ws.getByLabel(/^Overall rationale/).fill(`${note}: preferred because its answer matches the task's expected value.`);
}

test("blind preference review by two reviewers produces agreement statistics and an exportable dataset", async ({ page, request }) => {
  test.setTimeout(180_000);
  const run = await createFinishedRun(request, sandbox, uid("e2e-review"));
  const batch = uid("e2e-batch");
  await useSandbox(page, sandbox);

  // create the batch from the run through the UI
  await page.goto(`/runs/${run.id}`);
  await page.getByRole("button", { name: "Review batch…" }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByLabel(/^Batch name/).fill(batch);
  await dialog.getByLabel(/^Limit/).fill(String(ITEMS));
  await dialog.getByRole("button", { name: "Create batch" }).click();
  await expect(page).toHaveURL(new RegExp(`/reviews/${batch}$`));
  await expect(page.getByRole("heading", { name: batch })).toBeVisible();
  await expect(page.locator('[data-provenance="synthetic"]').first()).toBeVisible();
  await expect(page.getByTestId("agreement-human").getByTestId("n-annotations-human")).toHaveText("0 / 0");

  for (const [index, reviewer] of REVIEWERS.entries()) {
    await actAs(page, reviewer.email, reviewer.name);
    await page.goto(`/reviews/${batch}/workspace`);
    const ws = page.getByTestId("review-workspace");
    await expect(ws.getByTestId("reviewing-as")).toHaveText(reviewer.name);

    // blind: no model identity anywhere in the workspace
    await expect(ws.getByTestId("response-panel")).toHaveCount(2);
    await expect(ws).not.toContainText("mock-strong");
    await expect(ws).not.toContainText("mock-weak");

    if (index === 0) {
      // client-side enforcement of the API's minimum rationale length
      await ws.getByTestId("pref-3").click();
      await ws.getByLabel(/^Overall rationale/).fill("too short");
      await ws.getByTestId("save-stay").click();
      await expect(ws.getByText(/Write an overall rationale of at least 15 characters/)).toBeVisible();
      await expect(ws.getByText("Rate “Correctness”.")).toBeVisible();
      // keyboard shortcut selects a scale point
      await page.locator("body").click({ position: { x: 5, y: 400 } });
      await page.keyboard.press("7");
      await expect(ws.getByTestId("pref-7")).toHaveAttribute("aria-checked", "true");
    }

    for (let i = 0; i < ITEMS; i += 1) {
      const before = await ws.getAttribute("data-review-id");
      expect(before).toBeTruthy();
      // the two reviewers pick different strengths (and, on the last item, different sides)
      const preference = index === 0 ? 2 : i === ITEMS - 1 ? 7 : 3;
      await annotateCurrentItem(page, preference, `${reviewer.name} item ${i + 1}`);
      await ws.getByTestId("save-next").click();
      if (i < ITEMS - 1) await expect(ws).not.toHaveAttribute("data-review-id", before as string);
    }
    await expect(page.getByText("Nothing left for you in this batch")).toBeVisible();
  }

  // revise one's own annotation: the second reviewer reopens an item
  await page.goto(`/reviews/${batch}`);
  await expect(page.getByTestId("annotated-by-me")).toContainText(`${ITEMS}`);
  // reviewers cannot open the unblinded detail
  await page.getByRole("link", { name: "Detail" }).first().click();
  await expect(page.getByTestId("error-state")).toContainText(/editor/);
  await page.goBack();
  await page.getByRole("link", { name: "Revise" }).first().click();
  const ws = page.getByTestId("review-workspace");
  await expect(ws.getByTestId("revision-badge")).toContainText("revision 1 → 2");
  await ws.getByLabel(/^Overall rationale/).fill("Revised after a second read: the answer still matches the expected value.");
  await ws.getByTestId("save-stay").click();
  await expect(page.getByText("Saved as revision 2")).toBeVisible();

  // back to the admin: agreement per annotator type, kept separate
  await actAs(page, null, "Local Admin");
  await page.goto(`/reviews/${batch}`);
  const human = page.getByTestId("agreement-human");
  await expect(human.getByTestId("n-annotations-human")).toHaveText(`${ITEMS * 2} / ${ITEMS}`);
  await expect(human.getByText("Percentage agreement (direction)").locator("..")).toContainText("%");
  await expect(human.getByText("Cohen's κ (direction)")).toBeVisible();
  await expect(human.getByText("Krippendorff's α (ordinal)")).toBeVisible();
  await expect(page.getByTestId("agreement-automated").getByTestId("n-annotations-automated")).toHaveText("0 / 0");
  await expect(page.getByTestId("agreement-synthetic").getByTestId("n-annotations-synthetic")).toHaveText("0 / 0");

  // unblinded detail shows identities, both annotations and the revision history
  await page.getByRole("link", { name: "Detail" }).first().click();
  await expect(page.getByTestId("candidate-a-label")).toHaveText("mock-strong");
  await expect(page.getByTestId("candidate-b-label")).toHaveText("mock-weak");
  await expect(page.getByTestId("annotations-human").getByTestId("annotation")).toHaveCount(2);

  // adjudicate (server enforces a minimum note length)
  const adj = page.getByTestId("adjudication-card");
  await adj.getByTestId("adjudicate-preference").selectOption("2");
  await adj.getByLabel(/^Adjudication note/).fill("short");
  await adj.getByTestId("adjudicate-submit").click();
  await expect(adj.getByText(/at least 15 characters/).last()).toBeVisible();
  await adj.getByLabel(/^Adjudication note/).fill("A gives the expected answer verbatim; B does not.");
  await adj.getByTestId("adjudicate-submit").click();
  await expect(page.getByText("Adjudication saved")).toBeVisible();

  // export the human preference dataset
  await page.goto(`/reviews/${batch}`);
  await page.getByTestId("open-export").click();
  const download = page.waitForEvent("download");
  await page.getByTestId("export-download").click();
  const file = await download;
  expect(file.suggestedFilename()).toBe(`preferences-${batch}-human-preference.jsonl`);
  await expect(page.getByTestId("export-result")).toBeVisible();
  const shown = Number((await page.getByTestId("export-records").innerText()).match(/\d+/)?.[0]);
  expect(shown).toBeGreaterThanOrEqual(1);

  // the API agrees with what the dashboard displayed
  const stats = (await (await request.get(`${API}/reviews/stats/agreement?project_id=${sandbox.projectId}&batch=${batch}&annotator_type=human`)).json()) as { agreement: { n_annotations: number; reviewers: string[] } };
  expect(stats.agreement.n_annotations).toBe(ITEMS * 2);
  expect(stats.agreement.reviewers.sort()).toEqual(REVIEWERS.map((r) => r.email).sort());
});
