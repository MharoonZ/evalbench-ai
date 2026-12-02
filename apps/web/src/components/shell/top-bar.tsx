"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { ChevronsUpDown, CircleCheck, CircleX, FolderKanban, Loader, Menu, Monitor, Moon, Plus, Sun, UserRound } from "lucide-react";
import Link from "next/link";
import * as React from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogBody, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { DropdownMenu, DropdownMenuCheckItem, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Field } from "@/components/ui/form";
import { Input, Textarea } from "@/components/ui/input";
import { Tooltip } from "@/components/ui/tooltip";
import { api, errorMessage } from "@/lib/api/client";
import { updateSettings, useHydrated, useSettings } from "@/lib/api/config";
import { qk, useApiMutation, useHealth, useMe, useSystemInfo, useUsers } from "@/lib/api/hooks";
import type { Project } from "@/lib/api/types";
import { useCurrentProject } from "@/lib/project";
import { useTheme, type ThemeChoice } from "@/lib/theme";

const projectSchema = z.object({
  name: z.string().trim().min(1, "Name is required").max(200, "At most 200 characters"),
  description: z.string().max(2000),
});
type ProjectForm = z.infer<typeof projectSchema>;

function CreateProjectDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const form = useForm<ProjectForm>({ resolver: zodResolver(projectSchema), defaultValues: { name: "", description: "" } });
  const create = useApiMutation((body: ProjectForm) => api<Project>("/projects", { method: "POST", body }), {
    invalidate: [qk.projects],
    toastError: false,
    successMessage: (p) => `Project "${p.name}" created`,
    onSuccess: (p) => {
      updateSettings({ projectId: p.id });
      form.reset();
      onOpenChange(false);
    },
  });
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="sm">
        <form onSubmit={form.handleSubmit((v) => create.mutate(v))} noValidate>
          <DialogHeader>
            <DialogTitle>Create project</DialogTitle>
            <DialogDescription>Projects isolate models, datasets, runs and reviews.</DialogDescription>
          </DialogHeader>
          <DialogBody className="space-y-4">
            <Field label="Name" required error={form.formState.errors.name?.message}>
              <Input autoFocus autoComplete="off" {...form.register("name")} />
            </Field>
            <Field label="Description" error={form.formState.errors.description?.message}>
              <Textarea rows={3} {...form.register("description")} />
            </Field>
            {create.error ? (
              <p role="alert" className="text-sm text-danger">
                {errorMessage(create.error)}
              </p>
            ) : null}
          </DialogBody>
          <DialogFooter>
            <Button variant="secondary" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={create.isPending}>
              {create.isPending ? <Loader className="animate-spin" /> : null}
              Create project
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function ProjectSwitcher() {
  const { project, projects, isLoading, error } = useCurrentProject();
  const [open, setOpen] = React.useState(false);
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="secondary" className="max-w-[16rem] min-w-0 justify-between gap-2" aria-label={`Project: ${project?.name ?? "none selected"}. Switch project`} data-testid="project-switcher">
            <FolderKanban className="text-muted-foreground" />
            <span className="truncate">{project?.name ?? (isLoading ? "Loading…" : error ? "Projects unavailable" : "No project")}</span>
            <ChevronsUpDown className="!size-3.5 text-muted-foreground" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" className="w-72">
          <DropdownMenuLabel>Projects</DropdownMenuLabel>
          {projects.length === 0 ? <p className="px-2 py-1.5 text-xs text-muted-foreground">{error ? errorMessage(error) : isLoading ? "Loading…" : "No projects yet."}</p> : null}
          {projects.map((p) => (
            <DropdownMenuCheckItem key={p.id} checked={p.id === project?.id} onSelect={() => updateSettings({ projectId: p.id })}>
              <span className="min-w-0">
                <span className="block truncate">{p.name}</span>
                {p.description ? <span className="block truncate text-xs text-muted-foreground">{p.description}</span> : null}
              </span>
            </DropdownMenuCheckItem>
          ))}
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => setOpen(true)}>
            <Plus /> Create project…
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <CreateProjectDialog open={open} onOpenChange={setOpen} />
    </>
  );
}

function ConnectionStatus() {
  const hydrated = useHydrated();
  const { apiUrl } = useSettings();
  const health = useHealth();
  const state = !hydrated || health.isPending ? "checking" : health.isError ? "down" : "up";
  const label = { checking: "Checking API…", down: "API unreachable", up: "API connected" }[state];
  return (
    <Tooltip
      content={
        <span className="block space-y-0.5">
          <span className="block font-mono">{apiUrl}</span>
          <span className="block">{state === "down" ? errorMessage(health.error) : state === "up" ? "Health check passes. Re-checked every 15 s." : "Waiting for the first health check."}</span>
        </span>
      }
      side="bottom"
    >
      <Link href="/settings" data-testid="connection-status" data-state={state} className="hidden items-center gap-1.5 rounded-md px-2 py-1 text-xs font-medium text-muted-foreground hover:bg-surface-2 sm:inline-flex" aria-label={`${label} (${apiUrl}). Open settings`}>
        {state === "up" ? <CircleCheck className="size-3.5 text-success" /> : state === "down" ? <CircleX className="size-3.5 text-danger" /> : <Loader className="size-3.5 animate-spin" />}
        <span className={state === "down" ? "text-danger" : undefined}>{label}</span>
      </Link>
    </Tooltip>
  );
}

function UserMenu() {
  const me = useMe();
  const users = useUsers();
  const system = useSystemInfo();
  const { actingUser } = useSettings();
  const authDisabled = system.data?.auth_mode === "disabled";
  const acting = !!actingUser && me.data?.email === actingUser;
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" className="max-w-[15rem] min-w-0 gap-2 px-2" data-testid="user-menu" aria-label={me.data ? `Current user ${me.data.display_name}${acting ? " (acting as)" : ""}. Open user menu` : "User menu"}>
          <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-surface-3 text-muted-foreground">
            <UserRound className="!size-3.5" />
          </span>
          <span className="hidden min-w-0 text-left leading-tight md:block">
            <span className="block truncate text-xs font-medium" data-testid="current-user-name">
              {me.data?.display_name ?? (me.isError ? "Not signed in" : "…")}
            </span>
            <span className="block truncate text-2xs text-muted-foreground">{me.data ? `${acting ? "acting as · " : ""}${me.data.role}` : me.isError ? "API error" : ""}</span>
          </span>
          {acting ? <Badge variant="accent" className="hidden xl:inline-flex">Acting as</Badge> : null}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-80">
        <DropdownMenuLabel>Signed in as</DropdownMenuLabel>
        <div className="px-2 pb-2 text-sm">
          {me.data ? (
            <>
              <p className="font-medium">{me.data.display_name}</p>
              <p className="font-mono text-xs text-muted-foreground">{me.data.email}</p>
              <p className="mt-1 text-xs text-muted-foreground">Role: {me.data.role}</p>
            </>
          ) : (
            <p className="text-xs text-muted-foreground">{me.isError ? errorMessage(me.error) : "Loading…"}</p>
          )}
        </div>
        <DropdownMenuSeparator />
        <DropdownMenuLabel>Act as (local simulation)</DropdownMenuLabel>
        {system.data && !authDisabled ? (
          <p className="px-2 pb-2 text-xs leading-relaxed text-muted-foreground">This server enforces API keys, so identity comes from the key configured in Settings. “Act as” only works when the API runs with auth disabled.</p>
        ) : (
          <>
            <p className="px-2 pb-1 text-xs leading-relaxed text-muted-foreground">The API runs with auth disabled. Choose which existing user your requests are attributed to — e.g. to review as two different people.</p>
            <DropdownMenuCheckItem checked={!actingUser} onSelect={() => updateSettings({ actingUser: "" })}>
              Default (local admin)
            </DropdownMenuCheckItem>
            {(users.data?.items ?? [])
              .filter((u) => u.is_active)
              .map((u) => (
                <DropdownMenuCheckItem key={u.id} checked={actingUser === u.email} onSelect={() => updateSettings({ actingUser: u.email })} data-testid={`act-as-${u.email}`}>
                  <span className="min-w-0">
                    <span className="block truncate">{u.display_name}</span>
                    <span className="block truncate font-mono text-2xs text-muted-foreground">
                      {u.email} · {u.role}
                    </span>
                  </span>
                </DropdownMenuCheckItem>
              ))}
          </>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem asChild>
          <Link href="/settings">Connection &amp; user settings</Link>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

const THEMES: { value: ThemeChoice; label: string; icon: typeof Sun }[] = [
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
  { value: "system", label: "System", icon: Monitor },
];

export function ThemeToggle() {
  const { choice, resolved, setTheme } = useTheme();
  const hydrated = useHydrated();
  const Icon = hydrated && resolved === "dark" ? Moon : Sun;
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" size="icon" aria-label={`Theme: ${hydrated ? choice : "system"}. Change theme`} data-testid="theme-toggle">
          <Icon />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="min-w-36">
        <DropdownMenuLabel>Theme</DropdownMenuLabel>
        {THEMES.map((t) => (
          <DropdownMenuCheckItem key={t.value} checked={choice === t.value} onSelect={() => setTheme(t.value)} data-testid={`theme-${t.value}`}>
            <t.icon /> {t.label}
          </DropdownMenuCheckItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function TopBar({ onOpenNav }: { onOpenNav: () => void }) {
  return (
    <header className="sticky top-0 z-30 flex h-12 shrink-0 items-center gap-2 border-b border-border bg-surface/90 px-3 backdrop-blur sm:px-4">
      <Button variant="ghost" size="icon" className="lg:hidden" aria-label="Open navigation" onClick={onOpenNav}>
        <Menu />
      </Button>
      <ProjectSwitcher />
      <div className="flex-1" />
      <ConnectionStatus />
      <UserMenu />
      <ThemeToggle />
    </header>
  );
}
