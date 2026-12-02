"use client";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import * as React from "react";
import { Toaster } from "sonner";

import { ConfirmProvider } from "@/components/shared/confirm-dialog";
import { TooltipProvider } from "@/components/ui/tooltip";
import { ApiError } from "@/lib/api/client";
import { useSettings } from "@/lib/api/config";
import { useTheme } from "@/lib/theme";

function makeClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 5_000,
        refetchOnWindowFocus: false,
        // 4xx responses are deterministic: retrying only delays the error state
        retry: (count, error) => !(error instanceof ApiError && error.status >= 400 && error.status < 500) && count < 2,
      },
    },
  });
}

/** Drops every cached response when the connection identity changes (API URL, key or acting user). */
function ConnectionSync({ client }: { client: QueryClient }) {
  const { apiUrl, apiKey, actingUser } = useSettings();
  const identity = `${apiUrl}|${apiKey}|${actingUser}`;
  const previous = React.useRef(identity);
  React.useEffect(() => {
    if (previous.current !== identity) {
      previous.current = identity;
      void client.resetQueries();
    }
  }, [identity, client]);
  return null;
}

function ThemedToaster() {
  const { resolved } = useTheme();
  return (
    <Toaster
      theme={resolved}
      position="bottom-right"
      closeButton
      toastOptions={{
        classNames: {
          toast: "!bg-surface !text-foreground !border-border !shadow-pop !font-sans",
          description: "!text-muted-foreground whitespace-pre-line",
        },
      }}
    />
  );
}

export function Providers({ children }: { children: React.ReactNode }) {
  const [client] = React.useState(makeClient);
  return (
    <QueryClientProvider client={client}>
      <TooltipProvider delayDuration={250} skipDelayDuration={100}>
        <ConfirmProvider>
          <ConnectionSync client={client} />
          {children}
          <ThemedToaster />
        </ConfirmProvider>
      </TooltipProvider>
    </QueryClientProvider>
  );
}
