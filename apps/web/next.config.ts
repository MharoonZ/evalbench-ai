import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Self-contained server bundle for the Docker image (see Dockerfile).
  output: "standalone",
  reactStrictMode: true,
  poweredByHeader: false,
  // do not let `next dev` write AGENTS.md into the repository
  agentRules: false,
  experimental: { agentUpgrade: false },
  // This app lives in a monorepo; keep file tracing scoped to apps/web.
  outputFileTracingRoot: __dirname,
  turbopack: { root: __dirname },
};

export default nextConfig;
