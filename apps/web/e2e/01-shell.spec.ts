import { expect, test } from "@playwright/test";

import { ensureSandbox, uid, useSandbox, type Sandbox } from "./helpers";

let sandbox: Sandbox;
test.beforeAll(async ({ request }) => {
  sandbox = await ensureSandbox(request);
});
test.beforeEach(async ({ page }) => {
  await useSandbox(page, sandbox);
});

test("sidebar lists the fourteen sections in the specified order", async ({ page }) => {
  await page.goto("/");
  const labels = await page.getByRole("navigation", { name: "Main" }).getByRole("link").allInnerTexts();
  expect(labels.map((l) => l.trim())).toEqual([
    "Overview",
    "Models",
    "Datasets",
    "Evaluation Runs",
    "Model Comparison",
    "Coding Agents",
    "Human Review",
    "RAG Laboratory",
    "Inference Benchmarks",
    "ML Laboratory",
    "Fine-Tuning",
    "AI Safety",
    "Reports",
    "Settings",
  ]);
  await expect(page.getByTestId("connection-status")).toHaveAttribute("data-state", "up");
  await expect(page.getByTestId("project-switcher")).toContainText("E2E Sandbox");
});

test("theme choice persists across reloads without a flash of the wrong theme", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("theme-toggle").click();
  await page.getByTestId("theme-dark").click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.reload();
  // the class is applied by the inline head script, i.e. before hydration
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.getByTestId("theme-toggle").click();
  await page.getByTestId("theme-light").click();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
});

test("laboratory routes render connected pages, not placeholders", async ({ page }) => {
  const labs: [string, string][] = [
    ["/coding", "Coding Agents"],
    ["/rag", "RAG Laboratory"],
    ["/inference", "Inference Benchmarks"],
    ["/ml", "ML Laboratory"],
    ["/finetuning", "Fine-Tuning"],
    ["/safety", "AI Safety"],
  ];
  for (const [href, title] of labs) {
    await page.goto(href);
    await expect(page.getByRole("heading", { name: title, level: 1 })).toBeVisible();
    await expect(page.getByText("This section is being connected")).toHaveCount(0);
    await expect(page.getByTestId("error-state")).toHaveCount(0);
  }
  // the RAG list is a real, API-backed table (rows or its empty state), with a working create link
  await page.goto("/rag");
  await expect(page.getByRole("tab", { name: "Experiments" })).toBeVisible();
  await expect(page.getByRole("table").or(page.getByTestId("empty-state")).first()).toBeVisible();
  await page.getByRole("link", { name: "New experiment" }).first().click();
  await expect(page).toHaveURL(/\/rag\/new$/);
});

test("settings shows system facts reported by the API", async ({ page }) => {
  await page.goto("/settings");
  await expect(page.getByTestId("settings-connection")).toHaveAttribute("data-state", "up");
  await expect(page.getByTestId("execution-mode")).not.toBeEmpty();
  await expect(page.getByTestId("provider-keys")).toContainText("OPENAI_API_KEY");
  await expect(page.getByTestId("gpu-status")).toContainText(/available/);
  await expect(page.getByRole("heading", { name: "Audit log" })).toBeVisible();
});

test("an unreachable API produces an explicit error state with retry", async ({ page }) => {
  await page.addInitScript(() => window.localStorage.setItem("evalbench.settings.v1", JSON.stringify({ apiUrl: "http://127.0.0.1:9", apiKey: "", actingUser: "", projectId: "" })));
  await page.goto("/models");
  await expect(page.getByTestId("error-state")).toContainText("Cannot reach the EvalBench API");
  await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
  await expect(page.getByTestId("connection-status")).toHaveAttribute("data-state", "down");
});

test("model form: live capability detection, server issues, create, test connection, archive", async ({ page }) => {
  const name = uid("e2e-model");
  await page.goto("/models/new");
  await page.getByLabel(/^Name/).fill(name);

  // a provider that rejects temperature/seed → the form says so, using the server's validation
  await page.getByLabel(/^Provider/).selectOption("anthropic");
  await page.getByLabel(/^Model identifier/).fill("claude-test-model");
  await page.getByLabel(/^Seed/).fill("7");
  await expect(page.locator('[data-capability="supports_seed"]')).toHaveAttribute("data-supported", "false");
  await expect(page.getByTestId("server-issues")).toContainText(/seed/i);
  await expect(page.getByTestId("ignored-note").first()).toBeVisible();

  // api_key_env must be a variable NAME
  await page.getByLabel(/^API key environment variable/).fill("sk-not a name");
  await page.getByLabel(/^Seed/).click();
  await expect(page.getByText(/NAME of an environment variable/)).toBeVisible();
  await page.getByLabel(/^API key environment variable/).fill("");

  // switch to the mock provider and save
  await page.getByLabel(/^Provider/).selectOption("mock");
  await page.getByLabel(/^Model identifier/).fill("mock-strong");
  await expect(page.getByTestId("validation-verdict")).toHaveAttribute("data-valid", "true");
  await page.getByRole("button", { name: "Create model" }).click();
  await expect(page).toHaveURL(/\/models\/[0-9a-f-]{36}$/);
  await expect(page.getByRole("heading", { name })).toBeVisible();
  await expect(page.locator('[data-provenance="mock"]').first()).toBeVisible();

  await page.getByRole("button", { name: "Test connection" }).click();
  await expect(page.getByTestId("test-result")).toHaveAttribute("data-ok", "true");
  await expect(page.getByTestId("test-result")).toContainText("Estimated");

  await page.getByRole("button", { name: "Archive" }).click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Archive" }).click();
  await expect(page).toHaveURL(/\/models$/);
  await expect(page.getByRole("link", { name, exact: true })).toHaveCount(0);
});
