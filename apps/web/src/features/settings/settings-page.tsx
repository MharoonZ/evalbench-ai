"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Check, CircleCheck, CircleX, Eye, EyeOff, Loader, Minus, Monitor, Moon, Plus, RotateCcw, Sun } from "lucide-react";
import * as React from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";

import { DataTable, FilterField, type Column } from "@/components/shared/data-table";
import { JsonViewer } from "@/components/shared/json-viewer";
import { CopyButton, KeyValue, Mono, TimeAgo } from "@/components/shared/misc";
import { PageHeader } from "@/components/shared/page-header";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field } from "@/components/ui/form";
import { Input, Select } from "@/components/ui/input";
import { api, ApiError, errorMessage } from "@/lib/api/client";
import { DEFAULT_API_URL, updateSettings, useHydrated, useSettings } from "@/lib/api/config";
import { qk, useApiMutation, useAuditLogs, useHealth, useMe, useSystemInfo, useUsers } from "@/lib/api/hooks";
import type { AuditLog, SystemInfo, User, UserCreated } from "@/lib/api/types";
import { useTheme, type ThemeChoice } from "@/lib/theme";
import { cn } from "@/lib/utils";

// ------------------------------------------------------------------ connection

const connectionSchema = z.object({
  apiUrl: z
    .string()
    .trim()
    .min(1, "API URL is required")
    .refine((v) => /^https?:\/\/[^\s]+$/i.test(v), "Must start with http:// or https://")
    .refine((v) => !/\/api\/v1\/?$/.test(v), "Enter the origin only, without /api/v1"),
  apiKey: z.string().trim(),
});
type ConnectionForm = z.infer<typeof connectionSchema>;

function ConnectionCard() {
  const settings = useSettings();
  const hydrated = useHydrated();
  const health = useHealth();
  const me = useMe();
  const [showKey, setShowKey] = React.useState(false);
  const form = useForm<ConnectionForm>({ resolver: zodResolver(connectionSchema), values: hydrated ? { apiUrl: settings.apiUrl, apiKey: settings.apiKey } : undefined, defaultValues: { apiUrl: DEFAULT_API_URL, apiKey: "" } });
  const e = form.formState.errors;
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>API connection</CardTitle>
          <CardDescription>The dashboard is a pure client of the EvalBench API. It talks to the API directly from your browser.</CardDescription>
        </div>
        <span className="inline-flex items-center gap-1.5 text-xs font-medium" data-testid="settings-connection" data-state={health.isError ? "down" : health.data ? "up" : "checking"}>
          {health.isError ? <CircleX className="size-4 text-danger" /> : health.data ? <CircleCheck className="size-4 text-success" /> : <Loader className="size-4 animate-spin" />}
          {health.isError ? "Unreachable" : health.data ? "Connected" : "Checking…"}
        </span>
      </CardHeader>
      <CardContent>
        <form
          noValidate
          className="space-y-4"
          onSubmit={form.handleSubmit((v) => {
            updateSettings({ apiUrl: v.apiUrl.replace(/\/+$/, ""), apiKey: v.apiKey });
            form.reset(v);
          })}
        >
          <div className="grid gap-4 md:grid-cols-2">
            <Field label="API URL" required error={e.apiUrl?.message} hint={<>Origin of the API without <code className="font-mono">/api/v1</code>. Build-time default (<code className="font-mono">NEXT_PUBLIC_API_URL</code>): <code className="font-mono">{DEFAULT_API_URL}</code>.</>}>
              <Input type="url" inputMode="url" className="font-mono" autoComplete="off" spellCheck={false} {...form.register("apiUrl")} />
            </Field>
            <Field label="API key" error={e.apiKey?.message} hint="Sent as the X-API-Key header. Leave empty when the server runs with auth disabled.">
              <div className="relative">
                <Input type={showKey ? "text" : "password"} className="pr-9 font-mono" autoComplete="off" spellCheck={false} placeholder="eb_…" {...form.register("apiKey")} />
                <button type="button" className="absolute top-1 right-1 flex size-6 items-center justify-center rounded text-muted-foreground hover:bg-surface-2" aria-label={showKey ? "Hide API key" : "Show API key"} aria-pressed={showKey} onClick={() => setShowKey((s) => !s)}>
                  {showKey ? <EyeOff className="size-3.5" /> : <Eye className="size-3.5" />}
                </button>
              </div>
            </Field>
          </div>
          <Alert tone="warning" title="Where the key is stored">
            The URL and key are saved in this browser&apos;s <code>localStorage</code> so you stay connected after a reload. Any script running on this origin (for example through an XSS bug or a malicious browser extension) could read it, and it is not synced or encrypted. Use a key with the least privilege you need, prefer a private machine, and clear it here when you are done. The server only stores a SHA-256 hash of keys.
          </Alert>
          {health.isError ? (
            <Alert tone="danger" title="The API cannot be reached with the saved settings">
              {errorMessage(health.error)}
            </Alert>
          ) : me.isError ? (
            <Alert tone="danger" title={me.error?.status === 401 ? "The API rejected the credentials" : "Could not identify the current user"}>
              {errorMessage(me.error)}
            </Alert>
          ) : null}
          <div className="flex flex-wrap gap-2">
            <Button type="submit" disabled={!form.formState.isDirty} data-testid="save-connection">
              Save connection
            </Button>
            <Button
              variant="secondary"
              onClick={() => {
                updateSettings({ apiUrl: DEFAULT_API_URL, apiKey: "" });
                form.reset({ apiUrl: DEFAULT_API_URL, apiKey: "" });
              }}
            >
              <RotateCcw /> Reset to default and clear key
            </Button>
            <Button variant="ghost" onClick={() => void health.refetch()}>
              Re-check connection
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
}

// ------------------------------------------------------------------ identity + theme

function IdentityCard({ system }: { system: SystemInfo | undefined }) {
  const me = useMe();
  const users = useUsers();
  const { actingUser } = useSettings();
  const authDisabled = system?.auth_mode === "disabled";
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Acting user</CardTitle>
          <CardDescription>Who your requests are attributed to.</CardDescription>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        {me.data ? (
          <KeyValue
            columns={3}
            items={[
              { label: "Current user", value: <span data-testid="settings-me">{me.data.display_name}</span> },
              { label: "Email", value: <span className="font-mono text-xs">{me.data.email}</span> },
              { label: "Role", value: <Badge variant="outline">{me.data.role}</Badge> },
            ]}
          />
        ) : me.isError ? (
          <p className="text-sm text-danger">{errorMessage(me.error)}</p>
        ) : (
          <LoadingState variant="form" rows={1} />
        )}
        <Field
          label="Act as"
          hint={
            authDisabled
              ? "The API runs with auth disabled (local demo mode), so it accepts an X-EvalBench-User header naming an existing user. Use it to simulate several reviewers on one machine. Never run this mode on a network."
              : system
                ? "Disabled: this server enforces API keys, and identity comes from the key above. The acting-user header is ignored."
                : "Loading server mode…"
          }
        >
          <Select value={authDisabled ? actingUser : ""} disabled={!authDisabled} onChange={(e) => updateSettings({ actingUser: e.target.value })} className="max-w-md" data-testid="acting-user-select">
            <option value="">Default (local admin)</option>
            {(users.data?.items ?? [])
              .filter((u) => u.is_active)
              .map((u) => (
                <option key={u.id} value={u.email}>
                  {u.display_name} — {u.email} ({u.role})
                </option>
              ))}
          </Select>
        </Field>
      </CardContent>
    </Card>
  );
}

const THEMES: { value: ThemeChoice; label: string; icon: typeof Sun; hint: string }[] = [
  { value: "light", label: "Light", icon: Sun, hint: "Always light" },
  { value: "dark", label: "Dark", icon: Moon, hint: "Always dark" },
  { value: "system", label: "System", icon: Monitor, hint: "Follow the operating system" },
];

function ThemeCard() {
  const { choice, setTheme } = useTheme();
  const hydrated = useHydrated();
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Theme</CardTitle>
          <CardDescription>Saved in this browser.</CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        <div role="radiogroup" aria-label="Theme" className="grid max-w-md grid-cols-3 gap-2">
          {THEMES.map((t) => {
            const selected = hydrated && choice === t.value;
            return (
              <button key={t.value} type="button" role="radio" aria-checked={selected} onClick={() => setTheme(t.value)} className={cn("flex flex-col items-center gap-1 rounded-md border px-3 py-3 text-sm transition-colors", selected ? "border-accent bg-accent-soft text-accent-text ring-1 ring-accent" : "border-border hover:bg-surface-2")}>
                <t.icon className="size-4" />
                <span className="font-medium">{t.label}</span>
                <span className="text-2xs text-muted-foreground">{t.hint}</span>
              </button>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}

// ------------------------------------------------------------------ system info

function Bool({ value, yes = "yes", no = "no" }: { value: boolean; yes?: string; no?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-1 text-xs font-medium", value ? "text-success" : "text-muted-foreground")}>
      {value ? <Check className="size-3.5" aria-hidden /> : <Minus className="size-3.5" aria-hidden />}
      {value ? yes : no}
    </span>
  );
}

function SystemCard({ q }: { q: ReturnType<typeof useSystemInfo> }) {
  const s = q.data;
  return (
    <Card data-testid="system-info">
      <CardHeader>
        <div>
          <CardTitle>System</CardTitle>
          <CardDescription>Facts reported by the connected API deployment. No secret values are ever returned — only whether a key variable is set.</CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        {q.isError && !s ? (
          <ErrorState compact error={q.error} onRetry={() => void q.refetch()} />
        ) : !s ? (
          <LoadingState variant="form" rows={4} />
        ) : (
          <div className="space-y-5">
            <KeyValue
              columns={4}
              items={[
                { label: "Execution mode", value: <span className="font-mono" data-testid="execution-mode">{s.execution_mode}</span> },
                { label: "Auth mode", value: <span className="flex items-center gap-1.5 font-mono">{s.auth_mode}{s.auth_mode === "disabled" ? <Badge variant="warning">local demo only</Badge> : null}</span> },
                { label: "Artifact storage", value: <span className="font-mono">{s.artifact_backend}</span> },
                { label: "Code sandbox", value: s.sandbox.configured ? <span className="font-mono">{s.sandbox.mode}</span> : <span className="flex items-center gap-1.5"><Badge variant="neutral">unavailable</Badge><span className="text-xs text-muted-foreground">coding evaluations cannot execute code</span></span> },
              ]}
            />
            <div className="grid gap-5 lg:grid-cols-2">
              <div>
                <h3 className="mb-2 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Provider key variables (presence only)</h3>
                <ul className="divide-y divide-border rounded-md border border-border" data-testid="provider-keys">
                  {Object.entries(s.provider_keys_present).map(([name, present]) => (
                    <li key={name} className="flex items-center justify-between px-3 py-1.5">
                      <code className="font-mono text-xs">{name}</code>
                      <Bool value={present} yes="set" no="not set" />
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <h3 className="mb-2 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Hardware</h3>
                <KeyValue
                  columns={2}
                  items={[
                    { label: "CPU cores", value: <span className="font-mono">{s.hardware.cpu_count ?? "n/a"}</span> },
                    { label: "Memory", value: <span className="font-mono">{s.hardware.memory_gb !== undefined ? `${s.hardware.memory_gb} GB` : "n/a"}</span> },
                    { label: "Platform", value: <span className="font-mono text-xs break-all">{s.hardware.platform ?? "n/a"}</span> },
                    { label: "Python", value: <span className="font-mono">{s.hardware.python ?? "n/a"}</span> },
                  ]}
                />
                <div className="mt-3 rounded-md border border-border px-3 py-2" data-testid="gpu-status">
                  <p className="flex items-center gap-2 text-sm font-medium">
                    GPU <Badge variant={s.hardware.gpu?.available ? "success" : "neutral"}>{s.hardware.gpu?.available ? `${s.hardware.gpu.devices.length} device(s) available` : "not available"}</Badge>
                  </p>
                  {s.hardware.gpu?.available ? (
                    <JsonViewer value={s.hardware.gpu.devices} expandDepth={2} className="mt-2" label="GPU devices" />
                  ) : (
                    <p className="mt-1 text-xs text-muted-foreground">
                      No GPU was detected on the API host{s.hardware.gpu?.reason ? <> (<span className="font-mono">{s.hardware.gpu.reason}</span>)</> : null}. GPU-only measurements are reported as n/a on this deployment, never estimated.
                    </p>
                  )}
                </div>
              </div>
            </div>
            <div className="grid gap-5 lg:grid-cols-2">
              <div>
                <h3 className="mb-2 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Optional capabilities</h3>
                <ul className="grid grid-cols-2 gap-x-4 rounded-md border border-border px-3 py-1.5" data-testid="capabilities-list">
                  {Object.entries(s.capabilities)
                    .filter(([, v]) => typeof v === "boolean")
                    .map(([name, v]) => (
                      <li key={name} className="flex items-center justify-between gap-2 py-1">
                        <code className="font-mono text-xs">{name}</code>
                        <Bool value={v as boolean} yes="available" no="not installed" />
                      </li>
                    ))}
                </ul>
              </div>
              <div>
                <h3 className="mb-2 text-xs font-semibold tracking-wide text-subtle-foreground uppercase">Package versions</h3>
                <ul className="grid grid-cols-2 gap-x-4 rounded-md border border-border px-3 py-1.5">
                  {Object.entries(s.packages).map(([name, v]) => (
                    <li key={name} className="flex items-center justify-between gap-2 py-1">
                      <span className="font-mono text-xs">{name}</span>
                      <span className="font-mono text-xs text-muted-foreground">{v ?? "not installed"}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

// ------------------------------------------------------------------ users

const userSchema = z.object({
  email: z.string().trim().min(3, "Email is required").max(320).regex(/^[^@\s]+@[^@\s]+$/, "Enter a valid email address"),
  display_name: z.string().trim().min(1, "Display name is required").max(200),
  role: z.enum(["admin", "editor", "reviewer", "viewer"]),
});
type UserForm = z.infer<typeof userSchema>;

function CreateUserDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const form = useForm<UserForm>({ resolver: zodResolver(userSchema), defaultValues: { email: "", display_name: "", role: "reviewer" } });
  const e = form.formState.errors;
  const [created, setCreated] = React.useState<UserCreated | null>(null);
  const create = useApiMutation((v: UserForm) => api<UserCreated>("/users", { method: "POST", body: v }), {
    invalidate: [qk.users],
    toastError: false,
    onSuccess: (u) => setCreated(u),
    onError: (err: ApiError) => {
      if (err.status === 409) form.setError("email", { message: err.message });
    },
  });
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="sm">
        {created ? (
          <>
            <DialogHeader>
              <DialogTitle>User created</DialogTitle>
              <DialogDescription>
                {created.display_name} ({created.email}) · {created.role}
              </DialogDescription>
            </DialogHeader>
            <DialogBody className="space-y-3">
              <Alert tone="warning" title="Copy the API key now">
                This is the only time the key is shown. The server stores only a SHA-256 hash and cannot display it again; if it is lost, rotate the key through the API.
              </Alert>
              <div className="flex items-center gap-2 rounded-md border border-border bg-surface-2/60 px-3 py-2">
                <code className="min-w-0 flex-1 font-mono text-xs break-all" data-testid="new-api-key">
                  {created.api_key}
                </code>
                <CopyButton value={created.api_key} label="Copy API key" />
              </div>
            </DialogBody>
            <DialogFooter>
              <Button onClick={() => onOpenChange(false)}>I have copied the key</Button>
            </DialogFooter>
          </>
        ) : (
          <form noValidate onSubmit={form.handleSubmit((v) => create.mutate(v))}>
            <DialogHeader>
              <DialogTitle>Create user</DialogTitle>
              <DialogDescription>Creates an account and an API key. Requires the admin role.</DialogDescription>
            </DialogHeader>
            <DialogBody className="space-y-4">
              <Field label="Email" required error={e.email?.message}>
                <Input type="email" autoComplete="off" {...form.register("email")} />
              </Field>
              <Field label="Display name" required error={e.display_name?.message}>
                <Input autoComplete="off" {...form.register("display_name")} />
              </Field>
              <Field label="Role" required hint="viewer: read · reviewer: annotate · editor: create and change · admin: users and audit log">
                <Select {...form.register("role")}>
                  <option value="viewer">viewer</option>
                  <option value="reviewer">reviewer</option>
                  <option value="editor">editor</option>
                  <option value="admin">admin</option>
                </Select>
              </Field>
              {create.error && create.error.status !== 409 ? (
                <Alert tone="danger" title="The user could not be created">
                  {errorMessage(create.error)}
                  {create.error.detailLines.length ? <ul className="mt-1 list-disc pl-4">{create.error.detailLines.map((l, i) => <li key={i}>{l}</li>)}</ul> : null}
                </Alert>
              ) : null}
            </DialogBody>
            <DialogFooter>
              <Button variant="secondary" onClick={() => onOpenChange(false)}>
                Cancel
              </Button>
              <Button type="submit" disabled={create.isPending}>
                {create.isPending ? <Loader className="animate-spin" /> : null} Create user
              </Button>
            </DialogFooter>
          </form>
        )}
      </DialogContent>
    </Dialog>
  );
}

function UsersCard({ isAdmin, role }: { isAdmin: boolean; role: string | undefined }) {
  const q = useUsers();
  const [open, setOpen] = React.useState(false);
  const columns: Column<User>[] = [
    { id: "name", header: "Name", sortValue: (u) => u.display_name, cell: (u) => <span className="font-medium">{u.display_name}</span> },
    { id: "email", header: "Email", sortValue: (u) => u.email, cell: (u) => <span className="font-mono text-xs">{u.email}</span> },
    { id: "role", header: "Role", sortValue: (u) => u.role, cell: (u) => <Badge variant="outline">{u.role}</Badge> },
    { id: "key", header: "API key prefix", cell: (u) => (u.api_key_prefix ? <code className="font-mono text-xs">{u.api_key_prefix}…</code> : <span className="text-xs text-subtle-foreground" title="This account has no API key">none</span>) },
    { id: "active", header: "Active", cell: (u) => <Bool value={u.is_active} yes="active" no="inactive" /> },
    { id: "created", header: "Created", align: "right", sortValue: (u) => u.created_at, cell: (u) => <TimeAgo value={u.created_at} className="text-xs text-muted-foreground" /> },
  ];
  return (
    <section aria-labelledby="users-h" className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <h2 id="users-h" className="text-sm font-semibold">
          Users
        </h2>
        <Button variant="secondary" size="sm" disabled={!isAdmin} title={!isAdmin ? `Creating users requires the admin role${role ? ` (you are ${role})` : ""}.` : undefined} onClick={() => setOpen(true)} data-testid="create-user">
          <Plus /> Create user
        </Button>
      </div>
      <DataTable caption="Users" columns={columns} rows={q.data?.items} rowKey={(u) => u.id} isLoading={q.isPending} error={q.error} onRetry={() => void q.refetch()} dense empty={<EmptyState compact title="No users" />} />
      {open ? <CreateUserDialog open onOpenChange={setOpen} /> : null}
    </section>
  );
}

// ------------------------------------------------------------------ audit log

const AUDIT_PAGE = 20;
const ENTITY_TYPES = ["project", "user", "model_config", "dataset", "evaluation_task", "evaluation_run", "human_review"];

function AuditCard({ isAdmin, role, users }: { isAdmin: boolean; role: string | undefined; users: User[] }) {
  const [entity, setEntity] = React.useState("");
  const [offset, setOffset] = React.useState(0);
  const q = useAuditLogs({ limit: AUDIT_PAGE, offset, entity_type: entity || undefined }, isAdmin);
  const actor = (id: string | null) => (id ? (users.find((u) => u.id === id)?.email ?? id.slice(0, 8)) : "system");
  const columns: Column<AuditLog>[] = [
    { id: "time", header: "Time", cell: (l) => <TimeAgo value={l.created_at} className="text-xs" /> },
    { id: "actor", header: "Actor", cell: (l) => <span className="font-mono text-xs">{actor(l.actor_id)}</span> },
    { id: "action", header: "Action", cell: (l) => <code className="font-mono text-xs font-medium">{l.action}</code> },
    { id: "entity", header: "Entity", cell: (l) => <span className="flex items-center gap-1.5 text-xs"><Badge variant="neutral">{l.entity_type}</Badge>{l.entity_id ? <Mono value={l.entity_id} truncate={8} copy={false} /> : null}</span> },
    { id: "details", header: "Details", cell: (l) => (Object.keys(l.details ?? {}).length ? <code className="line-clamp-2 max-w-md font-mono text-2xs break-all text-muted-foreground" title={JSON.stringify(l.details)}>{JSON.stringify(l.details)}</code> : <span className="text-xs text-subtle-foreground">—</span>) },
  ];
  return (
    <section aria-labelledby="audit-h" className="space-y-2">
      <h2 id="audit-h" className="text-sm font-semibold">
        Audit log
      </h2>
      {!isAdmin ? (
        <Card>
          <EmptyState compact title="The audit log is restricted to admins" description={role ? `You are acting as “${role}”. Switch to an admin user to view it.` : "Sign in as an admin to view it."} />
        </Card>
      ) : (
        <DataTable
          caption="Audit log"
          columns={columns}
          rows={q.data?.items}
          rowKey={(l) => l.id}
          isLoading={q.isPending}
          isFetching={q.isPlaceholderData}
          error={q.error}
          onRetry={() => void q.refetch()}
          dense
          toolbar={
            <FilterField label="Entity type">
              <Select
                value={entity}
                onChange={(e) => {
                  setEntity(e.target.value);
                  setOffset(0);
                }}
                className="w-52"
              >
                <option value="">All entities</option>
                {ENTITY_TYPES.map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </Select>
            </FilterField>
          }
          pagination={q.data ? { total: q.data.total, limit: AUDIT_PAGE, offset, onChange: setOffset, noun: "entries" } : undefined}
          empty={<EmptyState compact title="No audit entries" />}
        />
      )}
    </section>
  );
}

export function SettingsPage() {
  const system = useSystemInfo();
  const me = useMe();
  const users = useUsers();
  const isAdmin = me.data?.role === "admin";
  return (
    <>
      <PageHeader title="Settings" description="Connection, identity and appearance for this browser, plus facts about the connected API deployment." />
      <div className="space-y-6">
        <ConnectionCard />
        <div className="grid gap-4 xl:grid-cols-2">
          <IdentityCard system={system.data} />
          <ThemeCard />
        </div>
        <SystemCard q={system} />
        <UsersCard isAdmin={!!isAdmin} role={me.data?.role} />
        <AuditCard isAdmin={!!isAdmin} role={me.data?.role} users={users.data?.items ?? []} />
      </div>
    </>
  );
}
