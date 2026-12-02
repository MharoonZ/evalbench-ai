# syntax=docker/dockerfile:1.7
# EvalBench AI dashboard — multi-stage build producing a small, non-root, standalone Next.js image.
#
#   docker build -t evalbench-web --build-arg NEXT_PUBLIC_API_URL=https://api.example.com apps/web
#   docker run --rm -p 3000:3000 evalbench-web
#
# NEXT_PUBLIC_API_URL is inlined into the client bundle at build time (it is the default API origin;
# users can still override it on the Settings page). The image contains no secrets.

ARG NODE_VERSION=22

# ---- dependencies (cached on package-lock.json) --------------------------------------------------
FROM node:${NODE_VERSION}-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json ./
# Optional: behind a TLS-inspecting proxy pass its CA bundle: docker build --secret id=extra_ca,src=ca.crt
RUN --mount=type=cache,target=/root/.npm --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/extra_ca; fi; \
    npm ci --no-audit --no-fund

# ---- build -------------------------------------------------------------------------------------
FROM node:${NODE_VERSION}-alpine AS build
WORKDIR /app
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL} \
    NEXT_TELEMETRY_DISABLED=1 \
    NODE_ENV=production
COPY --from=deps /app/node_modules ./node_modules
COPY . .
RUN npm run build

# ---- runtime -----------------------------------------------------------------------------------
FROM node:${NODE_VERSION}-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0
RUN addgroup -S -g 10001 evalbench && adduser -S -u 10001 -G evalbench evalbench
# `output: "standalone"` bundles only the files the server needs; static assets are copied next to it.
COPY --from=build --chown=10001:10001 /app/.next/standalone ./
COPY --from=build --chown=10001:10001 /app/.next/static ./.next/static
COPY --from=build --chown=10001:10001 /app/public ./public
USER 10001:10001
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:'+(process.env.PORT||3000)+'/').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["node", "server.js"]
