#!/usr/bin/env bash
# Deploy the copilot (API + UI, public) and its private Tool Service to Cloud Run.
#
#   PROJECT_ID=<gcp-project> ENV_FILE=<path-to-.env> deploy/cloudrun.sh
#
# Secret values are read from ENV_FILE (default .env, never printed, never committed) into Secret
# Manager under the "copilot-" prefix: DEPLOY_COPILOT_DATABASE_URL (PostgreSQL, sslmode=require),
# DEPLOY_REDIS_URL (rediss://), LIVE_MODE_TOKEN, SERPAPI_API_KEY, the Langfuse keys, and whichever model
# provider keys are set. Replay mode needs none of the model or provider keys at run time; they are
# there for the access-code-gated Live mode.
#
# REDIS_SIDECAR=1 runs Redis as a second container inside each service instead of a managed Redis. It keeps
# the demo up when no managed Redis is available: state is per instance and lost on restart, so the copilot
# is held to one instance, and Live mode stays closed because its spend ledger is not shared.
set -euo pipefail

PROJECT_ID=${PROJECT_ID:?set PROJECT_ID}
REGION=${REGION:-us-west1}
ENV_FILE=${ENV_FILE:-.env}
MIN_INSTANCES=${MIN_INSTANCES:-0}   # 1 removes cold starts while the demo is being reviewed
REDIS_SIDECAR=${REDIS_SIDECAR:-}
REPO=services
TAG=$(git rev-parse --short HEAD)
[ -n "$(git status --porcelain)" ] && TAG="$TAG-dirty-$(date -u +%Y%m%d%H%M%S)"  # uncommitted changes are built too
IMAGE=${IMAGE:-"$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/travel-copilot:$TAG"}
gc() { gcloud --project "$PROJECT_ID" --quiet "$@"; }

env_value() {  # value of KEY from the environment, else from ENV_FILE, without echoing it
  local value=${!1:-}
  [ -z "$value" ] && value=$(grep -E "^(export )?$1[[:space:]]*=" "$ENV_FILE" 2>/dev/null | tail -1 | cut -d= -f2- |
    sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e "s/^['\"]//" -e "s/['\"]$//")
  printf %s "$value"
}

put_secret() {  # put_secret NAME KEY [fallback KEY]; adds a version only when the value changed
  local name=$1 value current
  value=$(env_value "$2")
  [ -z "$value" ] && [ -n "${3:-}" ] && value=$(env_value "$3")
  [ -z "$value" ] && { echo "missing $2" >&2; exit 1; }
  gc secrets describe "$name" >/dev/null 2>&1 || gc secrets create "$name" --replication-policy=automatic >/dev/null
  current=$(gc secrets versions access latest --secret "$name" 2>/dev/null || true)
  if [ "$current" != "$value" ]; then
    printf %s "$value" | gc secrets versions add "$name" --data-file=- >/dev/null
    echo "secret $name updated"
  fi
}

if [ -z "${SKIP_SETUP:-}" ]; then  # the CD workflow deploys an image only; setup runs from a workstation
  gc services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
    secretmanager.googleapis.com iam.googleapis.com
  gc artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 ||
    gc artifacts repositories create "$REPO" --location "$REGION" --repository-format docker
  for sa in copilot copilot-tools; do
    gc iam service-accounts describe "$sa@$PROJECT_ID.iam.gserviceaccount.com" >/dev/null 2>&1 ||
      gc iam service-accounts create "$sa" --display-name "Travel $sa"
  done
fi
APP_SA="copilot@$PROJECT_ID.iam.gserviceaccount.com"
TOOL_SA="copilot-tools@$PROJECT_ID.iam.gserviceaccount.com"

APP_SECRETS="DATABASE_URL=copilot-database-url:latest,LIVE_MODE_TOKEN=copilot-live-mode-token:latest"
APP_SECRET_NAMES="copilot-database-url copilot-live-mode-token"
TOOL_SECRETS="SERPAPI_API_KEY=copilot-serpapi-api-key:latest"
TOOL_SECRET_NAMES="copilot-serpapi-api-key"
REDIS_ENV=""
REDIS_CONTAINER=()
APP_MAX=3
if [ -n "$REDIS_SIDECAR" ]; then
  REDIS_ENV=",REDIS_URL=redis://127.0.0.1:6379/0,RUN_RECOVERY_GRACE_SECONDS=300"
  REDIS_CONTAINER=(--container redis --image docker.io/library/redis:7-alpine --memory 256Mi)
  APP_MAX=1
else
  APP_SECRETS="$APP_SECRETS,REDIS_URL=copilot-redis-url:latest"
  APP_SECRET_NAMES="$APP_SECRET_NAMES copilot-redis-url"
  TOOL_SECRETS="$TOOL_SECRETS,REDIS_URL=copilot-redis-url:latest"
  TOOL_SECRET_NAMES="$TOOL_SECRET_NAMES copilot-redis-url"
fi
for optional in LANGFUSE_PUBLIC_KEY:copilot-langfuse-public-key LANGFUSE_SECRET_KEY:copilot-langfuse-secret-key \
    OPENAI_API_KEY:copilot-openai-api-key ANTHROPIC_API_KEY:copilot-anthropic-api-key \
    GEMINI_API_KEY:copilot-gemini-api-key; do
  key=${optional%%:*} secret=${optional##*:}
  if [ -n "${SKIP_SETUP:-}" ] && gc secrets describe "$secret" >/dev/null 2>&1 || [ -n "$(env_value "$key")" ]; then
    APP_SECRETS="$APP_SECRETS,$key=$secret:latest"
    APP_SECRET_NAMES="$APP_SECRET_NAMES $secret"
  fi
done

if [ -z "${SKIP_SETUP:-}" ]; then
  put_secret copilot-database-url DEPLOY_COPILOT_DATABASE_URL
  [ -z "$REDIS_SIDECAR" ] && put_secret copilot-redis-url DEPLOY_REDIS_URL
  put_secret copilot-live-mode-token LIVE_MODE_TOKEN
  put_secret copilot-serpapi-api-key SERPAPI_API_KEY serp_api_token
  for pair in ${APP_SECRETS//,/ }; do
    key=${pair%%=*} secret=${pair#*=}; secret=${secret%%:*}
    case "$secret" in copilot-database-url|copilot-redis-url|copilot-live-mode-token) ;; *) put_secret "$secret" "$key" ;; esac
  done
  for secret in $APP_SECRET_NAMES; do
    gc secrets add-iam-policy-binding "$secret" --member "serviceAccount:$APP_SA" \
      --role roles/secretmanager.secretAccessor >/dev/null
  done
  for secret in $TOOL_SECRET_NAMES; do
    gc secrets add-iam-policy-binding "$secret" --member "serviceAccount:$TOOL_SA" \
      --role roles/secretmanager.secretAccessor >/dev/null
  done
  # One multi-stage image: the UI is built with Node, then copied into the Python image.
  gc builds submit --tag "$IMAGE" .
fi

# Tool Service: no public access; only the copilot's identity may invoke it.
gc run deploy copilot-tools --region "$REGION" --service-account "$TOOL_SA" --no-allow-unauthenticated \
  --min-instances "$MIN_INSTANCES" --max-instances 2 \
  --container tools --image "$IMAGE" --port 8001 --command python --args=-m,services.tools.app.server \
  --set-env-vars "MCP_HOST=0.0.0.0$REDIS_ENV" --set-secrets "$TOOL_SECRETS" --memory 512Mi \
  ${REDIS_CONTAINER[@]+"${REDIS_CONTAINER[@]}"}
TOOL_URL=$(gc run services describe copilot-tools --region "$REGION" --format 'value(status.url)')
gc run services add-iam-policy-binding copilot-tools --region "$REGION" \
  --member "serviceAccount:$APP_SA" --role roles/run.invoker >/dev/null

LANGFUSE_URL=$(env_value LANGFUSE_BASE_URL)
LANGFUSE_URL=${LANGFUSE_URL:-https://cloud.langfuse.com}
# Copilot: public, serves the UI and the API. At most 20 requests per instance, so Cloud Run adds an
# instance before the 20-connection database pool queues. Cloud Run's front end appends the caller's
# address to X-Forwarded-For; the rate limit trusts that one hop.
gc run deploy copilot --region "$REGION" --service-account "$APP_SA" --allow-unauthenticated --timeout 900 \
  --min-instances "$MIN_INSTANCES" --max-instances "$APP_MAX" --concurrency 80 \
  --container copilot --image "$IMAGE" --port 8080 \
  --set-env-vars "MCP_URL=$TOOL_URL/mcp,TOOL_SERVICE_AUDIENCE=$TOOL_URL,LANGFUSE_BASE_URL=$LANGFUSE_URL,LANGFUSE_TRACING_ENVIRONMENT=demo,RATE_LIMIT_TRUSTED_PROXY_HOPS=1,RATE_LIMIT_REQUESTS=120,DATABASE_POOL_MAX_SIZE=20$REDIS_ENV" \
  --set-secrets "$APP_SECRETS" --memory 1Gi \
  ${REDIS_CONTAINER[@]+"${REDIS_CONTAINER[@]}"}
APP_URL=$(gc run services describe copilot --region "$REGION" --format 'value(status.url)')
echo "Copilot: $APP_URL"
# Replay smoke check: every recorded scenario through the public URL; no model or provider call.
# A new invoker binding can take a moment to apply, so one failed check is retried.
uv run --no-sync python -m scripts.smoke_replay --base-url "$APP_URL" ||
  { sleep 45; uv run --no-sync python -m scripts.smoke_replay --base-url "$APP_URL"; }
