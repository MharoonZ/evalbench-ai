import {
  BookOpen,
  Bot,
  Database,
  FileText,
  FlaskConical,
  Gauge,
  GitCompareArrows,
  LayoutDashboard,
  Layers,
  ListChecks,
  Settings,
  ShieldCheck,
  SlidersHorizontal,
  Users,
} from "lucide-react";
import type { ComponentType } from "react";

export interface NavItem {
  href: string;
  label: string;
  icon: ComponentType<{ className?: string }>;
  group: "evaluate" | "labs" | "system";
}

/** Main sidebar — the order is part of the product specification. */
export const NAV: NavItem[] = [
  { href: "/", label: "Overview", icon: LayoutDashboard, group: "evaluate" },
  { href: "/models", label: "Models", icon: Layers, group: "evaluate" },
  { href: "/datasets", label: "Datasets", icon: Database, group: "evaluate" },
  { href: "/runs", label: "Evaluation Runs", icon: ListChecks, group: "evaluate" },
  { href: "/compare", label: "Model Comparison", icon: GitCompareArrows, group: "evaluate" },
  { href: "/coding", label: "Coding Agents", icon: Bot, group: "labs" },
  { href: "/reviews", label: "Human Review", icon: Users, group: "labs" },
  { href: "/rag", label: "RAG Laboratory", icon: BookOpen, group: "labs" },
  { href: "/inference", label: "Inference Benchmarks", icon: Gauge, group: "labs" },
  { href: "/ml", label: "ML Laboratory", icon: FlaskConical, group: "labs" },
  { href: "/finetuning", label: "Fine-Tuning", icon: SlidersHorizontal, group: "labs" },
  { href: "/safety", label: "AI Safety", icon: ShieldCheck, group: "labs" },
  { href: "/reports", label: "Reports", icon: FileText, group: "system" },
  { href: "/settings", label: "Settings", icon: Settings, group: "system" },
];


export function isActive(pathname: string, href: string): boolean {
  if (href === "/") return pathname === "/";
  return pathname === href || pathname.startsWith(`${href}/`);
}
