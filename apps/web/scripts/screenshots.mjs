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
await light.close();

const dark = await session("dark");
await dark.shot("overview-dark", "/");
await dark.shot("run-detail-dark", `/runs/${multi.id}`, (p) => scrollToTop(p.getByTestId("model-card")));
await dark.shot("sample-inspection-dark", `/runs/${multi.id}/samples/${sample.id}`);
await dark.close();

await browser.close();
