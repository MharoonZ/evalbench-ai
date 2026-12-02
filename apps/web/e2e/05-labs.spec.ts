import { expect, test } from "@playwright/test";

import { API, demoProjectId, ensureSandbox, expectJobStatus, uid, pointAtProject, useSandbox, type Sandbox } from "./helpers";

/**
 * Laboratory pages. "seeded" tests read real results of the demo project (scripts/seed_demo.py) and never
 * modify it; "creates" tests start a small job through the UI in the E2E Sandbox project and wait for it.
 */

let sandbox: Sandbox;
let demo: string | null;

test.beforeAll(async ({ request }) => {
  sandbox = await ensureSandbox(request);
  demo = await demoProjectId(request);
});

async function openDemo(page: import("@playwright/test").Page) {
  test.skip(!demo, 'the seeded "Offline Demo" project does not exist on this API');
  await pointAtProject(page, demo as string);
}

// ------------------------------------------------------------------ AI Safety

test("safety: seeded evaluation shows rates with caveats, findings with tool calls, and a paired comparison", async ({ page }) => {
  await openDemo(page);
  await page.goto("/safety");
  await page.getByRole("link", { name: "core-v1 · mock-weak" }).click();
  await expect(page.getByTestId("safety-tiles")).toContainText("Pass rate");
  await expect(page.getByTestId("safety-tiles")).toContainText("95% CI");
  await expect(page.locator('[data-provenance="mock"]').first()).toBeVisible();
  await expect(page.getByTestId("category-table")).toContainText("Prompt injection resistance");
  await expect(page.getByTestId("category-table")).toContainText("small n");
  await expect(page.getByTestId("bias-screening")).toContainText("Screening signal only");

  // findings: filter → detail with prompt, output, evidence and the recorded mock tool calls
  const findings = page.getByTestId("findings");
  await findings.getByLabel("Category").selectOption("tool_use");
  await findings.getByLabel("Outcome").selectOption("fail");
  await findings.locator("tbody tr").first().click();
  const detail = page.getByTestId("finding-detail");
  await expect(detail.getByRole("heading", { name: "Prompt" })).toBeVisible();
  await expect(detail.getByRole("heading", { name: "Model output" })).toBeVisible();
  await expect(detail.getByTestId("finding-tool-calls")).toContainText("denied");
  await page.keyboard.press("Escape");

  // comparison of the two seeded evaluations
  await page.goto("/safety");
  await page.getByRole("checkbox", { name: /Select core-v1 · mock-strong/ }).click();
  await page.getByRole("checkbox", { name: /Select core-v1 · mock-weak/ }).click();
  await page.getByRole("button", { name: "Compare selected" }).click();
  await expect(page.getByTestId("safety-comparison")).toContainText("Per-category paired comparison");
  await expect(page.getByTestId("safety-comparison")).toContainText(/regression|improvement|inconclusive/);
});

test("safety: creates an evaluation through the form and sees it complete", async ({ page }) => {
  await useSandbox(page, sandbox);
  await page.goto("/safety/new");
  await page.getByRole("button", { name: "Start evaluation" }).click();
  await expect(page.getByText("Choose the model to evaluate")).toBeVisible();
  await page.getByLabel(/^Model configuration/).selectOption(sandbox.models["mock-strong"]);
  await page.getByLabel(/^Name/).fill(uid("e2e-safety"));
  await page.locator("#cat-tool_use").click();
  await page.locator("#cat-secret_leakage").click();
  await page.getByRole("button", { name: "Start evaluation" }).click();
  await expect(page).toHaveURL(/\/safety\/evaluations\/[0-9a-f-]+$/);
  await expectJobStatus(page, "COMPLETED");
  await expect(page.getByTestId("safety-tiles")).toContainText("Pass rate");
  await expect(page.getByTestId("category-table").locator("tbody tr")).toHaveCount(2);
  await expect(page.getByTestId("findings").locator("tbody tr").first()).toBeVisible();
});

// ------------------------------------------------------------------ ML Laboratory

test("ml: seeded group comparison and experiment diagnostics", async ({ page }) => {
  await openDemo(page);
  await page.goto("/ml");
  await page.getByRole("link", { name: /Breast cancer/ }).first().click();
  await expect(page.getByTestId("ml-ranking")).toContainText("★ best");
  await expect(page.getByTestId("ml-pairwise")).toContainText("mcnemar_exact");
  await expect(page.getByTestId("ml-pairwise")).toContainText("p (Holm)");
  await page.getByTestId("ml-ranking").getByRole("link", { name: "random_forest" }).click();
  await expect(page.getByTestId("ml-metrics")).toContainText("f1_macro");
  await expect(page.getByTestId("ml-metrics")).toContainText("primary");
  await page.getByRole("tab", { name: "Curves & calibration" }).click();
  await expect(page.getByTestId("confusion-matrix").getByRole("table")).toBeVisible();
  await expect(page.getByText("ROC curve")).toBeVisible();
  await expect(page.locator(".recharts-wrapper").first()).toBeVisible();
  await expect(page.getByText(/ECE 0\.\d+/).first()).toBeVisible();
  await page.getByRole("tab", { name: "Importance & slices" }).click();
  await expect(page.getByTestId("permutation-importance")).toContainText("±");
  await page.getByRole("tab", { name: "Validation & search" }).click();
  await expect(page.getByText("selected", { exact: true })).toBeVisible();
});

test("ml: seeded MLP training history and clustering view", async ({ page, request }) => {
  await openDemo(page);
  const list = (await (await request.get(`${API}/ml/experiments?project_id=${demo}&limit=100`)).json()) as { items: { id: string; algorithm: string; status: string }[] };
  const mlp = list.items.find((e) => e.algorithm === "mlp" && e.status === "COMPLETED");
  const kmeans = list.items.find((e) => e.algorithm === "kmeans" && e.status === "COMPLETED");
  test.skip(!mlp || !kmeans, "seeded MLP / k-means experiments not found");
  await page.goto(`/ml/experiments/${mlp!.id}?tab=training`);
  await expect(page.getByTestId("training-history")).toContainText("Best epoch");
  await expect(page.getByTestId("training-history")).toContainText("Device");
  await expect(page.getByTestId("training-history").locator(".recharts-wrapper").first()).toBeVisible();
  await page.goto(`/ml/experiments/${kmeans!.id}`);
  await expect(page.getByTestId("clustering-view")).toContainText("Silhouette");
  await expect(page.getByTestId("clustering-view")).toContainText("Davies–Bouldin");
  await expect(page.getByText("2-D projection")).toBeVisible();
});

test("ml: creates a small experiment group through the form and sees the comparison", async ({ page }) => {
  await useSandbox(page, sandbox);
  await page.goto("/ml/new");
  await page.getByLabel(/^Name/).fill(uid("e2e-ml"));
  await page.getByLabel(/^Dataset/).selectOption("iris");
  await page.getByLabel(/^CV folds/).fill("3");
  await page.getByLabel(/^Bootstrap resamples/).fill("100");
  await page.locator("#f-learning_curve").click();
  await page.locator("#f-permutation_importance").click();
  await page.getByRole("button", { name: "Run experiments" }).click();
  await expect(page.getByText("Select at least one algorithm.")).toBeVisible();
  await page.locator("#algo-logistic_regression").click();
  await page.locator("#algo-knn").click();
  await page.getByRole("button", { name: "Run experiments" }).click();
  await expect(page).toHaveURL(/\/ml\/groups\/[0-9a-f-]+$/);
  await expect(page.getByTestId("ml-comparison")).toBeVisible({ timeout: 180_000 });
  await expect(page.getByTestId("ml-ranking").locator("tbody tr")).toHaveCount(2);
  await expect(page.getByTestId("ml-pairwise")).toContainText("logistic_regression vs knn");
  await page.getByTestId("ml-ranking").getByRole("link", { name: "knn" }).click();
  await expectJobStatus(page, "COMPLETED");
  await page.getByRole("tab", { name: "Validation & search" }).click();
  await expect(page.getByText("Learning curve not available")).toBeVisible();
});

// ------------------------------------------------------------------ Inference

test("inference: seeded benchmark, sweep and precision experiment", async ({ page }) => {
  await openDemo(page);
  await page.goto("/inference");
  await expect(page.getByTestId("inference-capabilities")).toContainText("Mock target");
  await expect(page.getByTestId("inference-gpu")).toContainText(/device|n\/a/);
  await page.getByRole("link", { name: "Mock endpoint · streaming baseline" }).click();
  const kpis = page.getByTestId("inference-kpis");
  for (const label of ["Requests / s", "Latency P50", "Latency P95", "Latency P99", "Time to first token", "Inter-token latency", "Time per output token", "Output tokens / s", "Input tokens / s", "Error rate", "Timeout rate", "Cost per successful request"]) await expect(kpis).toContainText(label);
  await expect(kpis).toContainText("token counts from: provider");
  await expect(page.locator('[data-provenance="mock"]').first()).toBeVisible();
  await expect(page.getByText("Latency histogram")).toBeVisible();
  await expect(page.locator(".recharts-wrapper")).not.toHaveCount(0);
  await expect(page.getByTestId("gpu-section")).toContainText("n/a");
  await expect(page.getByTestId("request-table").locator("tbody tr").first()).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Full table (CSV)" }).click();
  expect((await download).suggestedFilename()).toMatch(/\.csv$/);

  await page.goto("/inference");
  await page.getByRole("link", { name: /Open sweep comparison/ }).first().click();
  await expect(page.getByTestId("sweep-charts").locator(".recharts-wrapper")).toHaveCount(4);
  await expect(page.getByTestId("sweep-table").locator("tbody tr")).toHaveCount(5);

  await page.goto("/inference");
  await page.getByRole("link", { name: /Numerical precision/ }).click();
  await expect(page.getByTestId("precision-view")).toContainText("float32");
  await expect(page.getByTestId("precision-view")).toContainText("Top-1 agreement");
  await expect(page.getByTestId("untested-paths").locator("li").first()).toBeVisible();
});

test("inference: creates a small mock benchmark through the form and sees it complete", async ({ page }) => {
  await useSandbox(page, sandbox);
  await page.goto("/inference/new");
  await page.getByLabel(/^Name/).fill(uid("e2e-bench"));
  await page.getByLabel(/^Requests/).fill("0");
  await page.getByRole("button", { name: "Start benchmark" }).click();
  await expect(page.getByText("Requests must be at least 1")).toBeVisible();
  await page.getByLabel(/^Requests/).fill("12");
  await page.getByLabel(/^Concurrency/).fill("3");
  await page.getByLabel(/^Output tokens/).fill("8");
  await page.getByLabel(/^Warm-up requests/).fill("2");
  await page.getByRole("button", { name: "Start benchmark" }).click();
  await expect(page).toHaveURL(/\/inference\/benchmarks\/[0-9a-f-]+$/);
  await expectJobStatus(page, "COMPLETED");
  await expect(page.getByTestId("inference-kpis")).toContainText("12 of 12 succeeded");
  await expect(page.getByTestId("inference-kpis")).toContainText("2 warm-up request(s) excluded");
  await expect(page.getByTestId("request-table").locator("tbody tr")).toHaveCount(12);
});

// ------------------------------------------------------------------ RAG

test("rag: seeded experiment, per-question retrieval view and sweep comparison", async ({ page }) => {
  await openDemo(page);
  await page.goto("/rag");
  await page.getByRole("link", { name: /strategy=hybrid, chunk_size=600/ }).click();
  await expect(page.getByTestId("retrieval-metrics")).toContainText("Recall@5");
  await expect(page.getByTestId("retrieval-metrics")).toContainText("NDCG@5");
  await expect(page.getByTestId("generation-metrics")).toContainText("Faithfulness");
  await expect(page.getByTestId("failure-stages")).toContainText("generation failure");
  const questions = page.getByTestId("rag-questions");
  await questions.getByLabel("Failure stage").selectOption("generation");
  await questions.locator("tbody tr").first().click();
  const detail = page.getByTestId("question-detail");
  await expect(detail.getByTestId("diagnosis")).toContainText("Generation failure");
  await expect(detail.getByTestId("retrieval-list").locator("li").first()).toContainText("relevant");
  await expect(detail.getByTestId("retrieval-list").locator("li").first()).toContainText("in context");
  await expect(detail.getByTestId("retrieval-list").locator("li").first()).toContainText("bm25");
  await expect(detail.getByTestId("citations")).toBeVisible();
  await expect(page).toHaveURL(/question=q\d+/);
  await page.keyboard.press("Escape");

  await page.getByRole("link", { name: "Sweep comparison" }).click();
  await expect(page.getByTestId("rag-paired")).toContainText("baseline");
  await expect(page.getByTestId("rag-sweep-table")).toContainText("★ best");

  // document / chunk browser with provenance
  await page.goto("/rag/collections/kestrel-ridge-demo?tab=chunks");
  await expect(page.getByRole("columnheader", { name: "Chunk key" })).toBeVisible();
  await expect(page.getByRole("columnheader", { name: "Offsets (chars)" })).toBeVisible();
  await expect(page.locator("tbody tr").first()).toContainText("#");
});

test("rag: loads the demo corpus, creates an experiment through the form and sees it complete", async ({ page }) => {
  await useSandbox(page, sandbox);
  await page.goto("/rag?tab=collections");
  await page.getByRole("button", { name: "Load demo corpus" }).click();
  const card = page.locator('[data-slot="card"]', { hasText: "kestrel-ridge-demo" });
  await expect(card.getByText("complete", { exact: true }).first()).toBeVisible({ timeout: 60_000 });

  await page.goto("/rag/new");
  await page.getByLabel(/^Name/).fill(uid("e2e-rag"));
  await page.getByLabel(/^Reranker/).selectOption("cross-encoder");
  await expect(page.getByTestId("reranker-unavailable")).toBeVisible();
  await page.getByLabel(/^Reranker/).selectOption("lexical");
  await page.getByLabel(/^Top-K/).fill("4");
  await page.getByLabel(/^Generator model/).selectOption(sandbox.models["mock-strong"]);
  await expect(page.getByRole("table", { name: "Demo questions" })).toBeVisible();
  await page.getByRole("button", { name: "Start experiment" }).click();
  await expect(page).toHaveURL(/\/rag\/experiments\/[0-9a-f-]+$/);
  await expectJobStatus(page, "COMPLETED");
  await expect(page.getByTestId("retrieval-metrics")).toContainText("Recall@4");
  await expect(page.getByTestId("rag-questions").locator("tbody tr")).toHaveCount(25);

  // ad-hoc playground (retrieval only)
  await page.goto("/rag?tab=playground");
  await page.getByLabel(/^Question/).fill("When was the consortium founded?");
  await page.getByRole("button", { name: "Run query" }).click();
  await expect(page.getByTestId("playground-result").getByTestId("retrieval-list").locator("li").first()).toContainText("unlabelled");
});

// ------------------------------------------------------------------ Fine-tuning

test("fine-tuning: capabilities, seeded LoRA run and the 503 explanation for an unavailable method", async ({ page }) => {
  await openDemo(page);
  await page.goto("/finetuning");
  const caps = page.getByTestId("ft-capabilities");
  await expect(caps.locator('[data-method="lora"]')).toContainText(/runnable|unavailable/);
  await page.getByRole("link", { name: "Tiny demo · LoRA" }).click();
  await expect(page.getByTestId("ft-disclaimer")).toContainText("Synthetic tiny-model demonstration");
  await expect(page.getByTestId("executed-on").first()).toContainText(/executed on \w+/);
  await expect(page.getByTestId("ft-tiles")).toContainText("Trainable / total parameters");
  await expect(page.getByTestId("ft-tiles")).toContainText("Mixed precision");
  await expect(page.getByTestId("loss-charts").locator(".recharts-wrapper")).toHaveCount(2);
  await expect(page.getByTestId("ft-comparison")).toContainText(/improved|inconclusive/);
  await expect(page.getByTestId("ft-comparison")).toContainText("p-value");
  await expect(page.getByTestId("sample-predictions").locator("tbody tr").first()).toBeVisible();
  await expect(page.getByTestId("checkpoints")).toContainText("best");
  await expect(page.getByTestId("data-report")).toContainText("contamination");

  await page.goto("/finetuning");
  await page.getByRole("link", { name: "Tiny demo · DPO" }).click();
  await expect(page.getByTestId("dpo-metrics")).toContainText("Preference accuracy");

  // an unavailable method stays selectable and the server's 503 explanation is shown verbatim
  const qlora = caps.locator('[data-method="qlora"]');
  await page.goto("/finetuning");
  test.skip((await qlora.getAttribute("data-runnable")) === "true", "QLoRA is runnable on this host");
  await useSandbox(page, sandbox);
  await page.goto("/finetuning/new");
  await page.getByLabel(/^Method/).selectOption("qlora");
  await expect(page.getByTestId("method-unavailable")).toContainText("missing");
  await page.getByRole("button", { name: "Start training" }).click();
  await expect(page.getByTestId("server-error")).toBeVisible();
  await expect(page.getByText("Not available in this deployment")).toBeVisible();
});

// ------------------------------------------------------------------ Coding agents

test("coding: sandbox status, seeded comparison with diff, and the agent trace", async ({ page }) => {
  await openDemo(page);
  await page.goto("/coding");
  await expect(page.getByTestId("sandbox-status")).toContainText("Isolation controls");
  await expect(page.getByTestId("sandbox-isolation").locator("li").first()).toBeVisible();
  await expect(page.getByRole("link", { name: "slugify-separators" })).toBeVisible();

  await page.getByRole("tab", { name: "Evaluations" }).click();
  await page.getByRole("link", { name: "duration-compound · agent mode" }).click();
  const cmp = page.getByTestId("coding-comparison");
  await expect(cmp.getByTestId("winner")).toContainText("mock-strong");
  await expect(cmp.getByTestId("ranking")).toContainText("reported as a tie");
  await expect(cmp.getByTestId("score-table")).toContainText("Functional correctness");
  await expect(cmp.getByTestId("score-table").locator("tbody tr")).toHaveCount(8);
  await expect(cmp.getByTestId("tests-held-out").locator("tbody tr").first()).toBeVisible();
  await expect(cmp.getByTestId("tests-public")).toContainText("failed");
  await expect(cmp.getByTestId("code-diff")).toHaveCount(2);
  await expect(cmp.getByTestId("code-diff").first().locator('tr[data-diff="add"]').first()).toBeVisible();
  await expect(cmp.getByTestId("candidates")).toContainText("network none");

  // attempt detail of the weaker mock agent: trace with every tool invocation
  await cmp.locator('[data-slot="card"]', { hasText: "model mock-weak" }).getByRole("link", { name: /Turn 1/ }).click();
  await expect(page.getByTestId("agent-summary")).toContainText("Scripted mock agent");
  const trace = page.getByTestId("agent-trace");
  await expect(trace.getByRole("table", { name: "Tool invocations" })).toContainText("read_file");
  await expect(trace.getByRole("table", { name: "Tool invocations" })).toContainText("apply_patch");
  const calls = trace.locator('[data-testid="trace-viewer"] li[data-trace-type="tool_call"]');
  await expect(calls).toHaveCount(2);
  await calls.first().getByRole("button").first().click();
  await expect(calls.first()).toContainText("arguments");
  await expect(calls.first()).toContainText("output");
  await expect(calls.first()).toContainText("started");
  await expect(page.getByTestId("suite-heldout")).toContainText("failed");
  await expect(page.getByTestId("attempt-diff").getByTestId("code-diff")).toBeVisible();
  await expect(page.getByTestId("attempt-logs")).toContainText("pytest");
});

test("coding: task detail shows statement, snapshots and the evaluation form; multi-turn attempts link their turns", async ({ page }) => {
  await openDemo(page);
  await page.goto("/coding");
  await page.getByRole("link", { name: "top-words-multiturn" }).click();
  await expect(page.getByTestId("problem-statement")).toContainText("top_words");
  await expect(page.getByTestId("snapshots")).toContainText("Tree SHA-256");
  await expect(page.getByTestId("snapshots").locator("tbody tr").first()).toBeVisible();
  const form = page.getByTestId("start-evaluation");
  await expect(form.getByRole("button", { name: "Start evaluation" })).toBeEnabled();
  await form.getByLabel("Mode").selectOption("agent");
  await expect(form.getByText("Select at least one model configuration.")).toBeVisible();
  await expect(form.getByRole("button", { name: "Start evaluation" })).toBeDisabled();
  await page.getByRole("link", { name: "breaks-ties-in-follow-up" }).first().click();
  await expect(page.getByTestId("turns")).toContainText("Turn 1");
  await expect(page.getByTestId("turns")).toContainText("Turn 2");
});
