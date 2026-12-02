#!/usr/bin/env node
// Captures documentation screenshots of the RUNNING dashboard against the live API (real data only).
//
//   npm run build && npm run start:standalone &     # dashboard on http://localhost:3000
//   npm run screenshots                             # writes ../../docs/screenshots/*.png
//
// Env: SCREENSHOT_BASE_URL (default http://localhost:3000), SCREENSHOT_API_URL (default http://127.0.0.1:8000),
//      SCREENSHOT_PROJECT (project name, default "Offline Demo"), PW_CHROMIUM (browser binary).
import { existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "@playwright/test";

const BASE = process.env.SCREENSHOT_BASE_URL ?? "http://localhost:3000";
const API_ORIGIN = process.env.SCREENSHOT_API_URL ?? "http://127.0.0.1:8000";
const API = `${API_ORIGIN}/api/v1`;
const PROJECT = process.env.SCREENSHOT_PROJECT ?? "Offline Demo";
const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "docs", "screenshots");
const preinstalled = process.env.PW_CHROMIUM ?? "/opt/pw-browsers/chromium";

const get = async (path) => {
  const res = await fetch(API + path);
  if (!res.ok) throw new Error(`${path} → ${res.status}`);
  return res.json();
};

const project = (await get("/projects?limit=500")).items.find((p) => p.name === PROJECT);
if (!project) throw new Error(`project "${PROJECT}" not found — seed the demo first (scripts/seed_demo.py)`);
const pid = project.id;
const runs = (await get(`/runs?project_id=${pid}&limit=100`)).items;
const multi = runs.find((r) => r.status === "PARTIALLY_COMPLETED" && Object.keys(r.summary?.models ?? {}).length >= 2) ?? runs.find((r) => Object.keys(r.summary?.models ?? {}).length >= 2);
if (!multi) throw new Error("no finished run with two models found");
const [modelA, modelB] = Object.keys(multi.summary.models);
const sample = (await get(`/runs/${multi.id}/samples?limit=1&model=${encodeURIComponent(modelA)}`)).items[0];
const dataset = (await get(`/datasets?project_id=${pid}`)).items[0];
const batches = await get(`/reviews/batches?project_id=${pid}`);
const responseBatch = batches.find((b) => !b.batch.includes("coding")) ?? batches[0];
const codingBatch = batches.find((b) => b.batch.includes("coding"));


// ---- laboratories: pick real seeded results (nothing is created here)
const first = (list, pred = () => true) => list.find(pred) ?? null;
const codingAttempts = (await get(`/coding/attempts?project_id=${pid}&limit=200`)).items;
const agentAttempt = first(codingAttempts, (a) => a.mode === "agent" && a.status === "COMPLETED" && a.passed === false) ?? first(codingAttempts, (a) => a.mode === "agent");
const ragExperiments = (await get(`/rag/experiments?project_id=${pid}&limit=100`)).items;
const ragExperiment = first(ragExperiments, (e) => e.status === "COMPLETED" && e.config?.generator);
const ragQuestion = ragExperiment ? first((await get(`/rag/experiments/${ragExperiment.id}/results?limit=100`)).items, (r) => r.failure_stage === "generation") : null;
const benchmarks = (await get(`/inference/benchmarks?project_id=${pid}&limit=100`)).items;
const benchmark = first(benchmarks, (b) => b.kind === "benchmark" && b.status === "COMPLETED");
const sweepPoint = first(benchmarks, (b) => b.kind === "sweep_point" && b.group_id);
const mlGroups = (await get(`/ml/groups?project_id=${pid}`)).items;
const mlGroup = first(mlGroups, (g) => g.task_type === "classification" && g.n_experiments > 1) ?? first(mlGroups);
const mlExperiment = mlGroup ? first((await get(`/ml/experiments?project_id=${pid}&group_id=${mlGroup.group_id}&limit=100`)).items, (e) => e.algorithm === "random_forest" && e.status === "COMPLETED") : null;
const ftRuns = (await get(`/finetuning/runs?project_id=${pid}&limit=100`)).items;
const ftRun = first(ftRuns, (r) => r.method === "lora" && r.status === "COMPLETED") ?? first(ftRuns, (r) => r.status === "COMPLETED");
const safetyEvaluation = first((await get(`/safety/evaluations?project_id=${pid}&limit=100`)).items, (e) => e.status === "COMPLETED" && (e.summary?.n_fail ?? 0) > 0);

mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch({ executablePath: existsSync(preinstalled) ? preinstalled : undefined, args: ["--no-sandbox"] });

/** Scroll so that `locator` sits just below the sticky top bar. */
async function scrollToTop(locator) {
  await locator.first().evaluate((el) => {
    el.scrollIntoView({ block: "start" });
    window.scrollBy(0, -72);
  });
}

async function session(theme) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, colorScheme: theme });
  await context.addInitScript(
    ([settings, t]) => {
      window.localStorage.setItem("evalbench.settings.v1", settings);
      window.localStorage.setItem("evalbench.theme", t);
    },
    [JSON.stringify({ apiUrl: API_ORIGIN, apiKey: "", actingUser: "", projectId: pid }), theme],
  );
  const page = await context.newPage();
  const shot = async (name, path, prepare) => {
    await page.goto(BASE + path, { waitUntil: "networkidle" });
    if (prepare) await prepare(page);
    await page.waitForTimeout(500);
    await page.screenshot({ path: join(OUT, `${name}.png`) });
    console.log(`wrote docs/screenshots/${name}.png  ←  ${path}`);
  };
  return { shot, close: () => context.close() };
}

const light = await session("light");
await light.shot("overview", "/");
await light.shot("overview-history", "/", (p) => scrollToTop(p.getByRole("heading", { name: "Evaluation history" })));
await light.shot("run-detail", `/runs/${multi.id}`);
await light.shot("run-detail-metrics", `/runs/${multi.id}`, (p) => scrollToTop(p.getByTestId("model-card")));
await light.shot("sample-inspection", `/runs/${multi.id}/samples/${sample.id}`);
await light.shot("sample-inspection-trace", `/runs/${multi.id}/samples/${sample.id}`, async (p) => {
  await p.locator('[data-testid="trace-viewer"] li[data-trace-type="model_call"] button').first().click();
  await scrollToTop(p.getByRole("heading", { name: "Execution trace" }));
});
await light.shot("model-comparison", `/compare?mode=models&run=${multi.id}&a=${encodeURIComponent(modelA)}&b=${encodeURIComponent(modelB)}`, (p) => p.getByTestId("comparison").waitFor());
if (responseBatch) {
  await light.shot("human-review-workspace", `/reviews/${encodeURIComponent(responseBatch.batch)}/workspace`, (p) => p.getByTestId("preference-scale").waitFor());
  await light.shot("human-review-batch", `/reviews/${encodeURIComponent(responseBatch.batch)}`, (p) => p.getByTestId("agreement-human").waitFor());
}
if (codingBatch) await light.shot("human-review-coding-diff", `/reviews/${encodeURIComponent(codingBatch.batch)}/workspace`, (p) => p.getByTestId("code-diff").first().waitFor());
if (dataset) await light.shot("dataset-detail", `/datasets/${dataset.id}`, (p) => p.getByRole("table").first().waitFor());
await light.shot("models-form", "/models/new", async (p) => {
  // filled in to show live capability detection; nothing is saved
  await p.getByLabel(/^Name/).fill("claude-example");
  await p.getByLabel(/^Provider/).selectOption("anthropic");
  await p.getByLabel(/^Model identifier/).fill("claude-example-model");
  await p.getByLabel(/^Seed/).fill("7");
  await p.getByTestId("server-issues").waitFor();
});

// ---- laboratories
if (agentAttempt) {
  await light.shot("coding-comparison", `/coding/comparisons/${agentAttempt.comparison_id}`, async (p) => {
    await p.getByTestId("code-diff").first().waitFor();
    await scrollToTop(p.getByTestId("ranking"));
  });
  await light.shot("coding-agent-trace", `/coding/attempts/${agentAttempt.id}`, async (p) => {
    await p.locator('[data-testid="trace-viewer"] li[data-trace-type="tool_call"] button').first().click();
    await scrollToTop(p.getByTestId("agent-trace"));
  });
}
if (ragExperiment) {
  await light.shot("rag-experiment", `/rag/experiments/${ragExperiment.id}`, (p) => p.getByTestId("retrieval-metrics").waitFor());
  if (ragQuestion) await light.shot("rag-retrieval", `/rag/experiments/${ragExperiment.id}?question=${encodeURIComponent(ragQuestion.question_key)}`, (p) => p.getByTestId("retrieval-list").waitFor());
}
if (benchmark) await light.shot("inference-benchmark", `/inference/benchmarks/${benchmark.id}`, (p) => p.locator(".recharts-wrapper").first().waitFor());
if (sweepPoint) await light.shot("inference-sweep", `/inference/sweeps/${sweepPoint.group_id}`, (p) => p.locator(".recharts-wrapper").first().waitFor());
if (mlExperiment) {
  await light.shot("ml-experiment", `/ml/experiments/${mlExperiment.id}?tab=diagnostics`, (p) => p.locator(".recharts-wrapper").first().waitFor());
  await light.shot("ml-comparison", `/ml/groups/${mlGroup.group_id}`, async (p) => {
    await p.getByTestId("ml-pairwise").waitFor();
    await scrollToTop(p.getByTestId("ml-ranking"));
  });
}
if (ftRun) await light.shot("finetuning-run", `/finetuning/runs/${ftRun.id}`, async (p) => {
  await p.locator(".recharts-wrapper").first().waitFor();
  await scrollToTop(p.getByTestId("ft-tiles"));
});
if (safetyEvaluation) await light.shot("safety-evaluation", `/safety/evaluations/${safetyEvaluation.id}`, (p) => p.getByTestId("category-table").waitFor());
await light.close();

const dark = await session("dark");
await dark.shot("overview-dark", "/");
await dark.shot("run-detail-dark", `/runs/${multi.id}`, (p) => scrollToTop(p.getByTestId("model-card")));
await dark.shot("sample-inspection-dark", `/runs/${multi.id}/samples/${sample.id}`);
if (benchmark) await dark.shot("inference-benchmark-dark", `/inference/benchmarks/${benchmark.id}`, (p) => p.locator(".recharts-wrapper").first().waitFor());
await dark.close();

await browser.close();
