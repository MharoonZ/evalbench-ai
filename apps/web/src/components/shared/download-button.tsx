"use client";

import { Download, Loader } from "lucide-react";
import * as React from "react";

import { Button, type ButtonProps } from "@/components/ui/button";
import { ApiError, type QueryValue } from "@/lib/api/client";
import { downloadFile, type DownloadResult } from "@/lib/api/download";
import { notify } from "@/lib/toast";

/**
 * Button that performs an authenticated download and reports the outcome.
 * A 503 "unavailable" (optional capability missing on the server) is shown with the server's explanation
 * and remembered via `onUnavailable`, so the option stays visible but explains itself.
 */
export function DownloadButton({
  path,
  query,
  fallbackName,
  children,
  onDone,
  onUnavailable,
  readText,
  ...props
}: Omit<ButtonProps, "onClick"> & {
  path: string;
  query?: Record<string, QueryValue>;
  fallbackName?: string;
  readText?: boolean;
  onDone?: (result: DownloadResult) => void;
  onUnavailable?: (message: string) => void;
}) {
  const [busy, setBusy] = React.useState(false);
  return (
    <Button
      variant="secondary"
      size="sm"
      {...props}
      disabled={busy || props.disabled}
      onClick={async () => {
        setBusy(true);
        try {
          const result = await downloadFile(path, { query, fallbackName, readText });
          notify.success("Download started", result.filename);
          onDone?.(result);
        } catch (e) {
          if (e instanceof ApiError && e.status === 503) {
            onUnavailable?.(e.message);
            notify.warning("Not available on this server", e.message);
          } else {
            notify.error(e, "Download failed");
          }
        } finally {
          setBusy(false);
        }
      }}
    >
      {busy ? <Loader className="animate-spin" /> : <Download />}
      {children}
    </Button>
  );
}
