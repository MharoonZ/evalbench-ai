import { expect, type APIRequestContext, type Page } from "@playwright/test";

export const API_ORIGIN = process.env.E2E_API_URL ?? "http://127.0.0.1:8000";
export const API = `${API_ORIGIN}/api/v1`;
const SANDBOX_PROJECT = "E2E Sandbox";

/** Unique, human-readable suffix so every test run creates its own resources. */
export function uid(prefix: string): string {
  return `${prefix}-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
}

async function json<T>(res: Awaited<ReturnType<APIRequestContext["get"]>>): Promise<T> {
  if (!res.ok()) throw new Error(`${res.url()} → ${res.status()} ${await res.text()}`);
  return (await res.json()) as T;
}

export interface Sandbox {
  projectId: string;
  models: Record<"mock-strong" | "mock-weak" | "mock-judge" | "mock-flaky", string>;
}

/**
 * Get-or-create the project the suite works in, with four mock model configurations.
 * Keeping e2e data in its own project leaves demo projects untouched.
 */
export async function ensureSandbox(request: APIRequestContext): Promise<Sandbox> {
  const projects = await json<{ items: { id: string; name: string }[] }>(await request.get(`${API}/projects?limit=500`));
  let project = projects.items.find((p) => p.name === SANDBOX_PROJECT);
  if (!project) {
    project = await json<{ id: string; name: string }>(await request.post(`${API}/projects`, { data: { name: SANDBOX_PROJECT, description: "Created by the dashboard's Playwright suite. Mock models and synthetic data only." } }));
  }
  const existing = await json<{ items: { id: string; name: string }[] }>(await request.get(`${API}/models?project_id=${project.id}&limit=500`));
  const models = {} as Sandbox["models"];
  for (const name of ["mock-strong", "mock-weak", "mock-judge", "mock-flaky"] as const) {
    let m = existing.items.find((x) => x.name === name);
    if (!m) {
      m = await json<{ id: string; name: string }>(await request.post(`${API}/models`, { data: { project_id: project.id, name, provider: "mock", model_id: name, pricing: { input_per_mtok: 0.5, output_per_mtok: 1.5, currency: "USD" } } }));
    }
    models[name] = m.id;
  }
  return { projectId: project.id, models };
}

/** Point the dashboard at the sandbox project (and optionally an acting user) before the app boots. */
export async function useSandbox(page: Page, sandbox: Sandbox, actingUser = ""): Promise<void> {
  await page.addInitScript(
    ([key, value]) => {
      // keep an acting user chosen later through the UI across reloads
      if (!window.localStorage.getItem(key)) window.localStorage.setItem(key, value);
    },
    ["evalbench.settings.v1", JSON.stringify({ apiUrl: API_ORIGIN, apiKey: "", actingUser, projectId: sandbox.projectId })] as const,
  );
}

export const SAMPLES = [
  { id: "cap-1", input: "In the fictional atlas of Lumeria, what is the capital of Norvale? Answer with the city name only.", expected_output: "Estrin", category: "geography", difficulty: "easy", tags: ["recall"] },
  { id: "cap-2", input: "In the fictional atlas of Lumeria, what is the capital of Pellara? Answer with the city name only.", expected_output: "Quorth", category: "geography", difficulty: "easy", tags: ["recall"] },
  { id: "sum-1", input: "Compute 17 + 83. Answer with the number only.", expected_output: "100", category: "arithmetic", difficulty: "easy", tags: [] },
  { id: "sum-2", input: "Compute 49 + 65. Answer with the number only.", expected_output: "114", category: "arithmetic", difficulty: "easy", tags: [] },
  { id: "mul-1", input: "Compute 19 * 85. Answer with the number only.", expected_output: "1615", category: "arithmetic", difficulty: "medium", tags: [] },
  { id: "unit-1", input: "How many minutes are in 3 hours? Answer with the number only.", expected_output: "180", category: "units", difficulty: "easy", tags: [] },
];

export function samplesJsonl(): string {
  return SAMPLES.map((s) => JSON.stringify(s)).join("\n") + "\n";
}

export async function createDataset(request: APIRequestContext, sandbox: Sandbox, name: string): Promise<{ id: string; name: string }> {
  return json(await request.post(`${API}/datasets`, { data: { project_id: sandbox.projectId, name, description: "e2e synthetic dataset", is_synthetic: true, samples: SAMPLES } }));
}

export async function createTask(request: APIRequestContext, sandbox: Sandbox, name: string): Promise<{ id: string }> {
  return json(
    await request.post(`${API}/tasks`, {
      data: { project_id: sandbox.projectId, name, prompt_template: "{input}", scorers: [{ name: "normalized_exact_match", weight: 2 }, { name: "token_f1" }], pass_threshold: 0.5, primary_metric: "normalized_exact_match" },
    }),
  );
}

/** Create a run through the API and wait until it reaches a terminal state. */
export async function createFinishedRun(request: APIRequestContext, sandbox: Sandbox, name: string): Promise<{ id: string; name: string }> {
  const dataset = await createDataset(request, sandbox, `${name}-data`);
  const task = await createTask(request, sandbox, `${name}-task`);
  const run = await json<{ id: string; name: string }>(
    await request.post(`${API}/runs`, {
      headers: { "Idempotency-Key": name },
      data: { project_id: sandbox.projectId, name, task_id: task.id, dataset_id: dataset.id, model_config_ids: [sandbox.models["mock-strong"], sandbox.models["mock-weak"]], seed: 1 },
    }),
  );
  await expect
    .poll(async () => (await json<{ terminal: boolean }>(await request.get(`${API}/runs/${run.id}/progress`))).terminal, { timeout: 60_000, message: "run should reach a terminal state" })
    .toBe(true);
  return run;
}

export async function ensureUser(request: APIRequestContext, email: string, displayName: string, role: string): Promise<void> {
  const res = await request.post(`${API}/users`, { data: { email, display_name: displayName, role } });
  if (!res.ok() && res.status() !== 409) throw new Error(`could not create ${email}: ${res.status()} ${await res.text()}`);
}

/** Choose the acting user through the top-bar menu (local "auth disabled" simulation). */
export async function actAs(page: Page, email: string | null, expectedName: string): Promise<void> {
  await page.getByTestId("user-menu").click();
  if (email) await page.getByTestId(`act-as-${email}`).click();
  else await page.getByRole("menuitemradio", { name: /Default \(local admin\)/ }).click();
  await expect(page.getByTestId("current-user-name")).toHaveText(expectedName);
}

/** The seeded demo project ("Offline Demo", scripts/seed_demo.py) — read-only use in the lab specs. */
export async function demoProjectId(request: APIRequestContext): Promise<string | null> {
  const projects = await json<{ items: { id: string; name: string }[] }>(await request.get(`${API}/projects?limit=500`));
  return projects.items.find((p) => p.name === (process.env.E2E_DEMO_PROJECT ?? "Offline Demo"))?.id ?? null;
}

/** Point the dashboard at an arbitrary project before the app boots. */
export async function pointAtProject(page: Page, projectId: string): Promise<void> {
  await page.addInitScript(([key, value]) => window.localStorage.setItem(key, value), ["evalbench.settings.v1", JSON.stringify({ apiUrl: API_ORIGIN, apiKey: "", actingUser: "", projectId })] as const);
}

/** Wait until the job banner of a lab detail page reports the given terminal status. */
export async function expectJobStatus(page: Page, status: string, timeout = 120_000): Promise<void> {
  await expect(page.getByTestId("job-banner")).toHaveAttribute("data-job-status", status, { timeout });
}
