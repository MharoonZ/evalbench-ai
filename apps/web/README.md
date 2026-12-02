# EvalBench AI — web dashboard

Next.js (App Router) dashboard for the EvalBench API. It is a **pure client of the API**: every number on
every page is fetched from `/api/v1`, nothing is rendered on the server from secrets, and nothing is
simulated in the browser.

| | |
|---|---|
| Framework | Next.js 16 (App Router, Turbopack, `output: "standalone"`), React 19, TypeScript (strict) |
| UI | Tailwind CSS 4, shadcn/ui-style components on Radix primitives (`src/components/ui`), lucide icons |
| Data | TanStack Query 5, fetch-based API client, SSE via `fetch` streams |
| Forms | React Hook Form + Zod 4 |
| Charts | Recharts 3 behind wrappers (`src/components/charts`) |
| Tests | Playwright (e2e against the built app + live API), Vitest (pure helpers) |
| Fonts | Inter + JetBrains Mono variable fonts bundled from `@fontsource-variable/*` (no runtime font/CDN requests) |

## Run it

```bash
# 1. API (repo root): single process, SQLite, auth disabled, inline jobs — local use only
scripts/dev_api.sh                                    # http://127.0.0.1:8000
uv run python scripts/seed_demo.py --only core        # optional demo data (mock models, synthetic dataset)

# 2. Dashboard
cd apps/web
npm ci
npm run dev                                           # http://localhost:3000 (the API's default CORS origin)
```

`NEXT_PUBLIC_API_URL` (default `http://localhost:8000`) is the build-time default API origin; it can be
changed at runtime on **Settings** (stored in `localStorage`). The API must allow the dashboard's origin in
its CORS configuration (`http://localhost:3000` and `http://127.0.0.1:3000` by default).

| Command | Purpose |
|---|---|
| `npm run dev` | development server on :3000 |
| `npm run build` | production build (also type-checks) |
| `npm run start:standalone` | serve the build exactly like the Docker image does (`.next/standalone/server.js`) |
| `npm run lint` / `npm run typecheck` | ESLint (next/core-web-vitals + typescript) / `tsc --noEmit` |
| `npm test` | Vitest unit tests (`src/**/*.test.ts`) |
| `npm run e2e` | Playwright suite (see below) |
| `npm run screenshots` | regenerate `docs/screenshots/*.png` from the running app |

### Docker

```bash
docker build -t evalbench-web --build-arg NEXT_PUBLIC_API_URL=https://api.example.com apps/web
docker run --rm -p 3000:3000 evalbench-web
```

Multi-stage (`deps` → `build` → `runner`), standalone output, runs as uid 10001, has a health check and
contains no secrets.

## End-to-end tests

The suite drives the **built** app against a **live** API and creates everything it needs itself:

- a project named `E2E Sandbox` with mock model configurations (get-or-create, so demo projects stay untouched);
- uniquely named datasets, tasks, runs, review batches and two reviewer accounts per run of the suite.

```bash
scripts/dev_api.sh &                 # repo root — API with auth disabled (needed for "act as")
cd apps/web
npm run build
npm run e2e                          # starts `npm run start:standalone` itself, or reuses a server on :3000
```

| Variable | Default | Meaning |
|---|---|---|
| `E2E_BASE_URL` | `http://localhost:3000` | dashboard origin (must be CORS-allowed by the API) |
| `E2E_API_URL` | `http://127.0.0.1:8000` | API origin |
| `PW_CHROMIUM` | `/opt/pw-browsers/chromium` if present | Chromium binary. `@playwright/test` is pinned to 1.63.0; without a matching preinstalled browser run `npx playwright install chromium` |

Covered: shell (sidebar order, theme persistence, API-down state, connected lab routes, settings), model form
(live capability detection → create → test connection → archive), dataset import (invalid + valid file),
dataset editor (409 "no changes", new version, diff, export download), evaluation wizard → run completion →
sample inspection with trace, live SSE progress + cancel + resume, report export downloads (incl. the
optional-PDF explanation), model comparison, and blind human review as two acting users with agreement
statistics, revision, adjudication and preference export.

`05-labs.spec.ts` covers the six laboratories. Its "seeded" tests read the results of the demo project
(`Offline Demo`, created by `scripts/seed_demo.py`; override with `E2E_DEMO_PROJECT`) without modifying it and are
skipped when that project does not exist: safety evaluation + finding detail + comparison, ML group comparison /
diagnostics / MLP history / clustering, inference benchmark + sweep + precision, RAG experiment + retrieval view +
sweep, fine-tuning runs (and the 503 explanation for QLoRA on hosts without CUDA), coding comparison with diffs and
the agent trace. Its "creates" tests start a small job through the UI in `E2E Sandbox` and wait for completion:
a safety evaluation, an ML experiment group, a mock inference benchmark and a RAG experiment (after loading the
demo corpus through the UI).

## Structure

```
src/
  app/                      routes (thin): each page renders a feature component
    layout.tsx providers.tsx globals.css      shell, QueryClient/Tooltip/Confirm/Toaster providers, design tokens
    page.tsx                                  Overview
    models/ datasets/ runs/ compare/ reviews/ reports/ settings/
    coding/ rag/ inference/ ml/ finetuning/ safety/     laboratories: list, /new, detail and comparison routes (table below)
  features/<area>/          page implementations (overview, models, datasets, runs, compare, reviews, reports, settings,
                            coding, rag, inference, ml, finetuning, safety; labs/common.tsx = blocks shared by the six labs)
  components/
    ui/                     shadcn-style primitives: button, input/select/textarea, form (Field, FormSection), dialog,
                            dropdown-menu, tabs, tooltip, badge, card, table, skeleton, progress, alert, checkbox/switch
    shared/                 product building blocks (below)
    charts/                 Recharts wrappers
    shell/                  sidebar, top bar, project switcher, user menu, theme toggle, connection status
  lib/
    api/                    client.ts, config.ts, hooks.ts, types.ts, download.ts, sse.ts, use-run-progress.ts, use-job-polling.ts,
                            labs/{coding,rag,inference,ml,finetuning,safety}.ts (types + hooks of one laboratory each)
    format.ts form.ts diff.ts theme.ts project.tsx nav.ts toast.ts use-*.ts
e2e/                        Playwright specs + helpers
scripts/                    start-standalone.mjs, screenshots.mjs
```

## Honesty rules the UI enforces

These mirror `docs/DEVELOPING.md` and are implemented in shared components so that pages get them for free:

- **Nothing synthetic looks real.** `MockBadge`, `SyntheticBadge`, `EstimatedBadge` and `MetricKindBadge`
  ("Model-based estimate") are rendered wherever `is_mock`, `is_synthetic`, `tokens_estimated` or
  `kind == "model_based"` is true.
- **A failure is never a zero.** `MetricValue` renders `FAILED` / `UNSUPPORTED` / `MISSING_DATA` as a status
  badge, `null` as `n/a` (with the reason in a tooltip when the API gives one) and shows how many results
  were excluded from a mean. All helpers in `lib/format.ts` return `n/a` for `null`/`NaN`.
- **Every action works or explains itself.** Disabled buttons carry a tooltip / `aria-label` with the reason
  (e.g. run cancel / retry, role restrictions); a 503 "unavailable" from the API is displayed verbatim and
  the option stays visible (PDF export).
- **Every page has loading, empty, error and partial-failure states** (`LoadingState`, `EmptyState`,
  `ErrorState` with the server's message + retry; tables keep stale rows with a notice when a refresh fails).

## Shared building blocks

### API client and typed query hooks — `src/lib/api`

```ts
import { api, ApiError } from "@/lib/api/client";          // api<T>(path, {method, query, body, headers, signal})
import { useApiQuery, useApiMutation, qk, useRuns } from "@/lib/api/hooks";
```

- `api()` prefixes `/api/v1`, adds `X-API-Key` / `X-EvalBench-User` from Settings, sends JSON or `FormData`,
  and throws `ApiError {status, code, message, details, detailLines, isNetwork}` built from the API's
  `{"error": {...}}` envelope. `fieldErrors(error)` maps server validation details to form fields.
- `useApiQuery(key, path, query?, opts?)` — a typed `useQuery` (no retries on 4xx, waits for hydration).
- `useApiMutation(fn, {invalidate, successMessage, toastError})` — mutation with error toast (server message
  + details), success toast and cache invalidation by key prefix.
- `qk` is the query-key factory; keys start with the resource name so `invalidate: [["runs"]]` refreshes
  every runs query. Changing the API URL, key or acting user resets the whole cache.
- `useRunProgress(runId, active)` — SSE (`/runs/{id}/events`) with polling fallback.
- `useJobPolling(key, path, {isTerminal?})` — polls any job resource with a `status` field until terminal.
- `downloadFile(path, {query, fallbackName, readText})` — authenticated blob download honouring
  `Content-Disposition`; `<DownloadButton path query>` wraps it with busy state, toasts and 503 handling.
- `readEventStream(path, onMessage, signal)` — SSE over `fetch` (EventSource cannot send auth headers).

### Components — `src/components/shared`

| Component | Use |
|---|---|
| `PageHeader` | one per page: breadcrumbs, `<h1>`, badges, description, actions |
| `DataTable` | dense table: `columns` (`cell`, optional `sortValue` for client-side sorting), server `pagination` (limit/offset), `toolbar` filter slot (`FilterField`), built-in loading / empty / error states, `onRowClick` |
| `StatusBadge`, `PassBadge` | one vocabulary for run / cell / metric / review statuses (icon + label, never colour alone) |
| `MockBadge`, `SyntheticBadge`, `EstimatedBadge`, `MetricKindBadge` | provenance (see honesty rules) |
| `MetricValue` | value with `status`, `null → n/a + reason`, 95% CI, estimate marker, excluded counts; formats `score/percent/ms/usd/int/number` |
| `EmptyState`, `ErrorState`, `LoadingState`, `QueryBoundary` | page and section states |
| `JsonViewer` | collapsible JSON tree with copy |
| `CodeDiffViewer` | unified diff → per-file blocks, line numbers, +/− markers (`parseUnifiedDiff` in `lib/diff.ts`) |
| `TraceViewer` | timeline of `{seq, type, name, timestamp, duration_ms, payload, error}` events with type filter and expandable payloads; used for evaluation traces and agent tool-call traces |
| `ConfirmProvider` / `useConfirm()` | promise-based confirm dialog: `if (await confirm({title, destructive: true})) …` |
| `notify` (`lib/toast.ts`) | `notify.success / info / warning / error(error)` |
| `Mono`, `CopyButton`, `TimeAgo`, `KeyValue`, `TextBlock`, `StatTile`, `Pagination` | small display helpers |
| `ResponsePanel`, `TestResults`, `ResponseMetrics` (`features/reviews/response-panel.tsx`) | one side of a pairwise comparison: text, or code diff + per-suite test results + scores |

### Charts — `src/components/charts`

`ChartCard` (title, legend, chart ⇄ table toggle), `GroupedBarChart` (optional CI whiskers via
`series[].errorKey`), `TrendLineChart`, `SegmentedBar`, `HBarList`, `ChartLegend`, `seriesColor(i)`,
`colorIndexMap(names)`.

Rules encoded there (please keep them when adding charts):

- categorical colours are the tokens `--series-1 … --series-8` in **fixed order**, assigned by a stable index
  of the entity (e.g. the model's position in the run), never by rank; light and dark values are separate,
  validated steps of the same hues;
- status colours (`--success/warning/danger-solid`) are reserved for states and always come with a label;
- one y-axis per chart; bars ≤ 24px with a 4px rounded data end; 2px lines; hairline solid grid;
- a legend whenever there are ≥ 2 series; text never wears the series colour;
- every chart has a hover/focus tooltip **and** a table view (pass `table` to `ChartCard`);
- `null` is a gap, never a zero.

### Theming

Design tokens are CSS variables in `app/globals.css` (`:root` and `.dark`), exposed to Tailwind through
`@theme inline` (`bg-surface`, `text-muted-foreground`, `border-border`, `text-danger`, …). The theme
(light / dark / system) is applied before first paint by an inline script (`lib/theme.ts`).

## Laboratories

Six laboratories are connected to their API routers (`apps/api/evalbench_api/routers/<lab>.py`). Each has a list,
a create flow and deep-linkable detail / comparison routes; tabs and selected items live in the query string.

| Lab | Routes | What the pages show |
|---|---|---|
| Coding Agents | `/coding` (`?tab=tasks\|evaluations`), `/coding/tasks/[id]`, `/coding/comparisons/[id]`, `/coding/attempts/[id]` | sandbox status and isolation controls; tasks with statement, constraints, snapshots; start an evaluation (bundled / pasted patches, agent models) or import external results (flagged *Imported · unverified*); side-by-side comparison: ranking with tie tolerance, score table with reasons, per-test matrices, regressions, static analysis, diffs; attempt detail with turns, suites, violations, logs and the agent trace; hand-off to blind human review |
| RAG Laboratory | `/rag` (`?tab=experiments\|collections\|playground`), `/rag/new`, `/rag/collections/[name]` (`?tab=documents\|chunks\|indexes`), `/rag/experiments/[id]` (`?question=`), `/rag/sweeps/[id]` (`?metric=`) | collections, upload, demo corpus, document / chunk browser with provenance, index builds; experiment / sweep form driven by `GET /rag/options`; retrieval + generation metrics with CIs and n, failure-stage breakdown, per-question retrieval visualisation; sweep chart, paired statistics vs baseline, best per metric; ad-hoc query playground |
| Inference Benchmarks | `/inference`, `/inference/new` (`?kind=benchmark\|sweep\|precision`), `/inference/benchmarks/[id]`, `/inference/sweeps/[id]` | capabilities (mock target, GPU reason, limits); benchmark / sweep / precision forms; live progress + cancel; KPI tiles with token-count source and unavailable reasons, histograms, latency over time, queue depth, server queue / GPU sections, request sample + full-table download; sweep charts and table; precision variants and untested paths |
| ML Laboratory | `/ml` (`?tab=groups\|datasets\|algorithms`), `/ml/new`, `/ml/groups/[id]`, `/ml/experiments/[id]` (`?tab=`) | dataset catalogue with EDA and CSV upload, algorithm catalogue, experiment-group form (split, CV, params, grid / random search); metrics per split with bootstrap CIs, confusion matrix, ROC / PR, calibration + ECE, learning curve, residuals, error slices, importances, CV folds, search candidates, MLP history, model download, clustering view; group ranking and pairwise paired tests |
| Fine-Tuning | `/finetuning`, `/finetuning/new`, `/finetuning/runs/[id]` | method capabilities with reasons, form from `GET /finetuning/default-config` (only edited fields are sent as overrides), live loss / learning-rate charts, parameters, memory, mixed precision, checkpoints, data report, paired base-vs-tuned evaluation, sample predictions, DPO metrics, `executed_on` and the tiny-demo disclaimer |
| AI Safety | `/safety` (`?tab=evaluations\|suites`), `/safety/new`, `/safety/evaluations/[id]`, `/safety/compare?baseline=&candidate=` | suite browser, evaluation form, pass rates with CIs and counts, controls reported separately, severity breakdown, over- / under-refusal, bias screening with its caveat, top failures, filterable findings with prompt / output / evidence / mock tool calls, JSONL / CSV export, paired comparison |

Shared lab building blocks: `features/labs/common.tsx` (`Section`, `MiniTable`, `JobBanner` with progress and a
self-explaining cancel button, `MutationError` — shows a 503 "unavailable" verbatim —, `NotesList`, `NaReason`,
`ManifestSection`, `useQueryParam`) and `components/charts/lab-charts.tsx` (`XYLineChart` for numeric x-axes,
`HistogramChart`, `ScatterPlot`, `Heatmap`; same rules as the other chart wrappers).

Honesty specifics: mock targets / mock agents / synthetic suites and tiny-demo models are badged from the API's
flags; `null` renders as `n/a` with the API's reason (GPU metrics on CPU hosts, TTFT without streaming, cost
without pricing); imported coding results are flagged as unverified; judge metrics carry the model-based-estimate
badge; token estimates carry `EstimatedBadge`; unavailable options (reranker, embedder, QLoRA, cuda) stay
selectable and the server's explanation is shown.

## Adding a lab page

To add another page to a laboratory (or a seventh laboratory):

1. **Types** — add the response shapes to `src/lib/api/labs/<lab>.ts` (core resources live in `src/lib/api/types.ts`).
2. **Hooks** — export them from the same `labs/<lab>.ts` module; keys start with the lab name:
   ```ts
   export const useBenchmarks = (projectId: string, params: { status?: string; limit: number; offset: number }) =>
     useApiQuery<Page<Benchmark>>(["inference", "list", projectId, params], "/inference/benchmarks",
       { project_id: projectId, ...params }, { enabled: !!projectId, placeholderData: keepPreviousData });
   ```
   For a job detail use `useJobPolling<Benchmark>(["inference", "detail", id], `/inference/benchmarks/${id}`)`.
3. **Feature** — create `src/features/inference/…` and render it from `src/app/inference/page.tsx`:
   ```tsx
   export function InferencePage() {
     return (
       <>
         <PageHeader title="Inference Benchmarks" description="…" actions={<Button>New benchmark</Button>} />
         <ProjectScope>{(projectId) => <BenchmarksTable projectId={projectId} />}</ProjectScope>
       </>
     );
   }
   ```
   `ProjectScope` (`lib/project.tsx`) supplies the selected project and its loading / error / empty states.
4. **Lists** → `DataTable` with `StatusBadge`; **numbers** → `MetricValue` (pass `reason` for `null`, e.g. the
   GPU-unavailable explanation from the API); **charts** → `ChartCard` + a wrapper; **logs / traces** →
   `TraceViewer`; **diffs** → `CodeDiffViewer`; **configs / manifests** → `JsonViewer`; **exports** →
   `DownloadButton`.
5. **Mutations** → `useApiMutation(fn, { invalidate: [["inference"]], successMessage })`; forms use
   `Field` / `FormSection` with React Hook Form + Zod (`lib/form.ts` has `numberField`, `jsonObjectField`).
6. Badge provenance (`MockBadge`, `SyntheticBadge`, `EstimatedBadge`) from the API's flags, and add a
   Playwright spec in `e2e/` that creates its own resources through `helpers.ts`.
