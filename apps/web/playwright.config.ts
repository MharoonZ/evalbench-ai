import { existsSync } from "node:fs";

import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end tests run against the BUILT app (standalone server) and a live EvalBench API.
 *
 *   E2E_BASE_URL   dashboard origin            (default http://localhost:3000 — must be CORS-allowed by the API)
 *   E2E_API_URL    API origin                  (default http://127.0.0.1:8000)
 *   PW_CHROMIUM    path to a Chromium binary   (default /opt/pw-browsers/chromium when it exists)
 */
const baseURL = process.env.E2E_BASE_URL ?? "http://localhost:3000";
const preinstalled = process.env.PW_CHROMIUM ?? "/opt/pw-browsers/chromium";
const executablePath = existsSync(preinstalled) ? preinstalled : undefined;

export default defineConfig({
  testDir: "./e2e",
  outputDir: "./test-results",
  timeout: 90_000,
  expect: { timeout: 15_000 },
  // The suite shares one API database and switches the acting user, so it runs serially.
  fullyParallel: false,
  workers: 1,
  retries: 0,
  forbidOnly: !!process.env.CI,
  reporter: [["list"]],
  use: {
    baseURL,
    trace: "off",
    screenshot: "only-on-failure",
    viewport: { width: 1440, height: 900 },
    acceptDownloads: true,
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 }, launchOptions: { executablePath, args: ["--no-sandbox"] } },
    },
  ],
  webServer: {
    // Serves the output of `npm run build`. An already running server on the port is reused.
    command: "npm run start:standalone",
    url: baseURL,
    reuseExistingServer: true,
    timeout: 60_000,
  },
});
