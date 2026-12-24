#!/usr/bin/env bash
set -euo pipefail

lesson_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-self-hosted}"
if [[ $# -gt 0 ]]; then shift; fi

case "$mode" in
  cloud)
    : "${LANGFUSE_PUBLIC_KEY:?Export your Langfuse Cloud public key}"
    : "${LANGFUSE_SECRET_KEY:?Export your Langfuse Cloud secret key}"
    export LANGFUSE_HOST="${LANGFUSE_BASE_URL:-${LANGFUSE_HOST:-https://cloud.langfuse.com}}"
    export LANGFUSE_BASE_URL="$LANGFUSE_HOST"
    ;;
  self-hosted)
    env_file="$lesson_dir/.env"
    if [[ ! -f "$env_file" ]]; then
      # The generated file is ignored by Git and reused on future runs.
      (
        umask 077
        for key in POSTGRES_PASSWORD CLICKHOUSE_PASSWORD REDIS_AUTH MINIO_ROOT_PASSWORD SALT ENCRYPTION_KEY NEXTAUTH_SECRET; do
          printf '%s=%s\n' "$key" "$(openssl rand -hex 32)"
        done
        printf 'LANGFUSE_PUBLIC_KEY=pk-lf-%s\n' "$(openssl rand -hex 16)"
        printf 'LANGFUSE_SECRET_KEY=sk-lf-%s\n' "$(openssl rand -hex 32)"
        ui_password="$(openssl rand -hex 32)"
        printf 'LANGFUSE_INIT_USER_PASSWORD=%s\nLANGFUSE_UI_PASSWORD=%s\n' "$ui_password" "$ui_password"
        printf 'LANGFUSE_INIT_USER_EMAIL=student@example.com\nLANGFUSE_UI_EMAIL=student@example.com\n'
        printf 'LANGFUSE_HOST=http://127.0.0.1:3005\n'
      ) > "$env_file"
    fi
    set -a
    source "$env_file"
    set +a
    compose=(docker compose --project-directory "$lesson_dir" --env-file "$env_file")
    "${compose[@]}" up -d
    LANGFUSE_HOST="http://$("${compose[@]}" port langfuse-web 3000)"
    export LANGFUSE_HOST LANGFUSE_BASE_URL="$LANGFUSE_HOST"
    for ((attempt=0; attempt<120; attempt++)); do
      if curl -fsS "$LANGFUSE_HOST/api/public/health" >/dev/null 2>&1; then
        break
      fi
      sleep 3
    done
    curl -fsS "$LANGFUSE_HOST/api/public/health" >/dev/null
    printf 'Langfuse UI: %s (login details in %s)\n' "$LANGFUSE_HOST" "$env_file"
    ;;
  *)
    printf 'Usage: %s [cloud|self-hosted] [command ...]\n' "$0" >&2
    exit 2
    ;;
esac

if [[ $# -gt 0 ]]; then
  exec "$@"
fi
printf 'Langfuse host: %s\n' "$LANGFUSE_HOST"
printf 'Run this script with a command after the mode to run experiments with these settings.\n'
