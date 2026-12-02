"use client";

import { FolderPlus } from "lucide-react";
import * as React from "react";

import { EmptyState, ErrorState, LoadingState } from "@/components/shared/states";
import { updateSettings, useSettings } from "@/lib/api/config";
import { useProjects } from "@/lib/api/hooks";
import type { Project } from "@/lib/api/types";

/** The selected project, validated against GET /projects (falls back to the first project). */
export function useCurrentProject(): { projectId: string; project: Project | null; projects: Project[]; isLoading: boolean; error: unknown; refetch: () => void } {
  const { projectId } = useSettings();
  const q = useProjects();
  const projects = q.data?.items ?? [];
  const match = projects.find((p) => p.id === projectId) ?? null;
  const fallback = match ?? projects[0] ?? null;
  React.useEffect(() => {
    if (q.data && fallback && fallback.id !== projectId) updateSettings({ projectId: fallback.id });
  }, [q.data, fallback, projectId]);
  return { projectId: fallback?.id ?? "", project: fallback, projects, isLoading: q.isPending, error: q.error, refetch: () => void q.refetch() };
}

/**
 * Wrap project-scoped page content: renders loading / API-error / "no project yet" states, otherwise
 * calls `children(projectId, project)`.
 */
export function ProjectScope({ children, loading }: { children: (projectId: string, project: Project) => React.ReactNode; loading?: React.ReactNode }) {
  const { projectId, project, isLoading, error, refetch } = useCurrentProject();
  if (project) return <>{children(projectId, project)}</>;
  if (error) return <ErrorState error={error} onRetry={refetch} />;
  if (isLoading) return <>{loading ?? <LoadingState variant="detail" />}</>;
  return <EmptyState icon={FolderPlus} title="No project yet" description="Create a project with the project switcher in the top bar. Models, datasets and runs all live inside a project." />;
}
