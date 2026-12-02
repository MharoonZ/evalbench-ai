"use client";

import { toast } from "sonner";

import { ApiError, errorMessage } from "@/lib/api/client";

/** Toast notifications. `notify.error` shows the server's message and validation details verbatim. */
export const notify = {
  success(title: string, description?: string) {
    toast.success(title, { description });
  },
  info(title: string, description?: string) {
    toast.message(title, { description });
  },
  warning(title: string, description?: string) {
    toast.warning(title, { description });
  },
  error(error: unknown, title?: string) {
    const message = errorMessage(error);
    const lines = error instanceof ApiError ? error.detailLines.slice(0, 4) : [];
    const description = [title ? message : null, ...lines].filter(Boolean).join("\n") || undefined;
    toast.error(title ?? message, { description, duration: 8000 });
  },
};
