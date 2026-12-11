# Stage 1: build the UI as static files.
FROM mirror.gcr.io/library/node:22-bookworm-slim AS web
WORKDIR /web
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY apps/web ./
RUN npm run build

# Stage 2: the Python services. One image runs both the copilot (API + UI) and the Tool Service;
# the command chooses which.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY services ./services
COPY fixtures ./fixtures
COPY replay ./replay
COPY --from=web /web/out ./apps/web/out
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app PYTHONUNBUFFERED=1 WEB_DIR=/app/apps/web/out
# Cloud Run sets PORT; locally it is 8000.
CMD ["sh", "-c", "exec uvicorn services.planner.app.api:app --host 0.0.0.0 --port ${PORT:-8000} --timeout-graceful-shutdown 8"]
