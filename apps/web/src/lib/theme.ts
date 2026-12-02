"use client";

import { useSyncExternalStore } from "react";

export type ThemeChoice = "light" | "dark" | "system";
export const THEME_KEY = "evalbench.theme";

/**
 * Inline script injected in <head> (see app/layout.tsx): applies the persisted or system theme
 * before first paint so there is no light/dark flash.
 */
export const themeInitScript = `(function(){try{var c=localStorage.getItem('${THEME_KEY}')||'system';var d=c==='dark'||(c==='system'&&window.matchMedia('(prefers-color-scheme: dark)').matches);var e=document.documentElement;e.classList.toggle('dark',d);e.dataset.theme=d?'dark':'light';e.dataset.themeChoice=c;}catch(e){}})();`;

const listeners = new Set<() => void>();

function getChoice(): ThemeChoice {
  try {
    const v = window.localStorage.getItem(THEME_KEY);
    return v === "light" || v === "dark" ? v : "system";
  } catch {
    return "system";
  }
}

function systemDark(): boolean {
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function apply(choice: ThemeChoice): void {
  const dark = choice === "dark" || (choice === "system" && systemDark());
  const el = document.documentElement;
  el.classList.toggle("dark", dark);
  el.dataset.theme = dark ? "dark" : "light";
  el.dataset.themeChoice = choice;
}

export function setTheme(choice: ThemeChoice): void {
  try {
    window.localStorage.setItem(THEME_KEY, choice);
  } catch {
    /* ignore */
  }
  apply(choice);
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  const onSystem = () => {
    if (getChoice() === "system") apply("system");
    listener();
  };
  mq.addEventListener("change", onSystem);
  return () => {
    listeners.delete(listener);
    mq.removeEventListener("change", onSystem);
  };
}

/** `choice` is what the user picked; `resolved` is what is actually displayed. */
export function useTheme(): { choice: ThemeChoice; resolved: "light" | "dark"; setTheme: (c: ThemeChoice) => void } {
  const snapshot = useSyncExternalStore(
    subscribe,
    () => `${getChoice()}|${getChoice() === "dark" || (getChoice() === "system" && systemDark()) ? "dark" : "light"}`,
    () => "system|light",
  );
  const [choice, resolved] = snapshot.split("|") as [ThemeChoice, "light" | "dark"];
  return { choice, resolved, setTheme };
}
