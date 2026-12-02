"use client";

import { PanelLeft, PanelLeftClose, X } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import * as React from "react";

import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { isActive, NAV } from "@/lib/nav";
import { cn } from "@/lib/utils";

import { TopBar } from "./top-bar";

const COLLAPSE_KEY = "evalbench.sidebar.collapsed";

function Logo({ collapsed }: { collapsed: boolean }) {
  return (
    <Link href="/" className="flex h-12 shrink-0 items-center gap-2 rounded-md px-3 font-semibold tracking-tight" aria-label="EvalBench AI — overview">
      <svg viewBox="0 0 24 24" className="size-6 shrink-0" aria-hidden>
        <rect x="1" y="1" width="22" height="22" rx="6" fill="var(--accent)" />
        <path d="M7 16.5V11m5 5.5V7.5m5 9V13" stroke="#fff" strokeWidth="2.2" strokeLinecap="round" />
      </svg>
      {collapsed ? null : (
        <span className="truncate text-[15px]">
          EvalBench <span className="font-normal text-muted-foreground">AI</span>
        </span>
      )}
    </Link>
  );
}

function NavList({ collapsed, onNavigate }: { collapsed: boolean; onNavigate?: () => void }) {
  const pathname = usePathname();
  const groups: { key: string; label: string }[] = [
    { key: "evaluate", label: "Evaluate" },
    { key: "labs", label: "Laboratories" },
    { key: "system", label: "Workspace" },
  ];
  // The list is one <ul> in the specified order; group labels are presentational separators.
  let lastGroup = "";
  return (
    <nav aria-label="Main" className="scrollbar-thin flex-1 overflow-y-auto px-2 pb-3">
      <ul className="space-y-0.5">
        {NAV.map((item) => {
          const active = isActive(pathname, item.href);
          const Icon = item.icon;
          const showLabel = item.group !== lastGroup;
          lastGroup = item.group;
          const link = (
            <Link
              href={item.href}
              onClick={onNavigate}
              aria-current={active ? "page" : undefined}
              aria-label={collapsed ? item.label : undefined}
              className={cn(
                "group flex h-8 items-center gap-2.5 rounded-md px-2.5 text-[13px] font-medium transition-colors",
                active ? "bg-accent-soft text-accent-text" : "text-muted-foreground hover:bg-surface-2 hover:text-foreground",
                collapsed && "justify-center px-0",
              )}
            >
              <Icon className="size-4 shrink-0" />
              {collapsed ? null : <span className="truncate">{item.label}</span>}
            </Link>
          );
          return (
            <React.Fragment key={item.href}>
              {showLabel ? (
                <li role="presentation" aria-hidden className={cn("px-2.5 pt-4 pb-1 text-2xs font-semibold tracking-wider text-subtle-foreground uppercase first:pt-1", collapsed && "px-0 text-center")}>
                  {collapsed ? <span className="mx-auto block h-px w-5 bg-border" /> : groups.find((g) => g.key === item.group)?.label}
                </li>
              ) : null}
              <li>{collapsed ? <Tooltip content={item.label} side="right">{link}</Tooltip> : link}</li>
            </React.Fragment>
          );
        })}
      </ul>
    </nav>
  );
}

/** Application frame: collapsible sidebar (drawer below the `lg` breakpoint), top bar and main region. */
export function AppShell({ children }: { children: React.ReactNode }) {
  const [collapsed, setCollapsed] = React.useState(false);
  const [mobileOpen, setMobileOpen] = React.useState(false);
  const pathname = usePathname();

  React.useEffect(() => {
    try {
      setCollapsed(window.localStorage.getItem(COLLAPSE_KEY) === "1");
    } catch {
      /* ignore */
    }
  }, []);
  React.useEffect(() => setMobileOpen(false), [pathname]);
  React.useEffect(() => {
    if (!mobileOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setMobileOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mobileOpen]);

  const toggleCollapsed = () =>
    setCollapsed((c) => {
      try {
        window.localStorage.setItem(COLLAPSE_KEY, c ? "0" : "1");
      } catch {
        /* ignore */
      }
      return !c;
    });

  return (
    <div className="flex min-h-dvh">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-[100] focus:rounded-md focus:bg-accent focus:px-3 focus:py-1.5 focus:text-accent-foreground">
        Skip to content
      </a>

      {/* desktop sidebar */}
      <aside data-collapsed={collapsed} className={cn("sticky top-0 hidden h-dvh shrink-0 flex-col border-r border-border bg-surface transition-[width] duration-150 lg:flex", collapsed ? "w-14" : "w-60")}>
        <div className={cn("flex items-center px-1", collapsed && "justify-center")}>
          <Logo collapsed={collapsed} />
        </div>
        <NavList collapsed={collapsed} />
        <div className={cn("border-t border-border p-2", collapsed && "flex justify-center")}>
          <Tooltip content={collapsed ? "Expand sidebar" : "Collapse sidebar"} side="right">
            <Button variant="ghost" size="icon" aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} aria-expanded={!collapsed} onClick={toggleCollapsed}>
              {collapsed ? <PanelLeft /> : <PanelLeftClose />}
            </Button>
          </Tooltip>
        </div>
      </aside>

      {/* mobile / tablet drawer */}
      {mobileOpen ? (
        <div className="fixed inset-0 z-40 lg:hidden">
          <button type="button" aria-label="Close navigation" className="absolute inset-0 bg-black/45" onClick={() => setMobileOpen(false)} />
          <aside className="absolute inset-y-0 left-0 flex w-64 flex-col border-r border-border bg-surface shadow-pop" role="dialog" aria-modal="true" aria-label="Navigation">
            <div className="flex items-center justify-between pr-2">
              <Logo collapsed={false} />
              <Button variant="ghost" size="icon" aria-label="Close navigation" onClick={() => setMobileOpen(false)}>
                <X />
              </Button>
            </div>
            <NavList collapsed={false} onNavigate={() => setMobileOpen(false)} />
          </aside>
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar onOpenNav={() => setMobileOpen(true)} />
        <main id="main" tabIndex={-1} className="mx-auto w-full max-w-[1480px] flex-1 px-4 py-5 focus:outline-none sm:px-6 lg:px-8">
          <React.Suspense fallback={null}>{children}</React.Suspense>
        </main>
      </div>
    </div>
  );
}
