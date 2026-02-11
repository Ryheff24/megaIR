#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

HOST="${IR_EVAL_SMOKE_HOST:-127.0.0.1}"
BACKEND_PORT="${IR_EVAL_SMOKE_BACKEND_PORT:-18000}"
FRONTEND_PORT="${IR_EVAL_SMOKE_FRONTEND_PORT:-15173}"
FRONTEND_MODE="${IR_EVAL_SMOKE_FRONTEND_MODE:-dev}"
REQUIRE_PROXY="${IR_EVAL_SMOKE_REQUIRE_PROXY:-1}"
MOCK_HPC_PORT="${IR_EVAL_SMOKE_HPC_PORT:-19000}"
USE_MOCK_HPC="${IR_EVAL_SMOKE_USE_MOCK_HPC:-1}"
TIMEOUT_SECS="${IR_EVAL_SMOKE_TIMEOUT:-45}"

if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
else
  PYTHON_BIN="python3"
fi

LOG_DIR="$(mktemp -d)"
BACKEND_LOG="$LOG_DIR/backend.log"
FRONTEND_LOG="$LOG_DIR/frontend.log"
MOCK_HPC_LOG="$LOG_DIR/mock-hpc.log"

BACKEND_PID=""
FRONTEND_PID=""
MOCK_HPC_PID=""
FAIL_COUNT=0
declare -a FAILURES
SMOKE_LAST_CODE="000"
SMOKE_LAST_BODY=""

kill_with_children() {
  local pid="$1"
  if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi

  if command -v pkill >/dev/null 2>&1; then
    pkill -TERM -P "$pid" 2>/dev/null || true
  fi
  kill "$pid" 2>/dev/null || true
  sleep 1

  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    if command -v pkill >/dev/null 2>&1; then
      pkill -KILL -P "$pid" 2>/dev/null || true
    fi
    kill -9 "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  kill_with_children "$FRONTEND_PID"
  wait "$FRONTEND_PID" 2>/dev/null || true

  kill_with_children "$BACKEND_PID"
  wait "$BACKEND_PID" 2>/dev/null || true

  kill_with_children "$MOCK_HPC_PID"
  wait "$MOCK_HPC_PID" 2>/dev/null || true
}

on_error() {
  echo "[smoke] failure; logs:"
  if [ -f "$BACKEND_LOG" ]; then
    echo "----- backend.log -----"
    tail -n 200 "$BACKEND_LOG" || true
  fi
  if [ -f "$FRONTEND_LOG" ]; then
    echo "----- frontend.log -----"
    tail -n 200 "$FRONTEND_LOG" || true
  fi
  if [ -f "$MOCK_HPC_LOG" ]; then
    echo "----- mock-hpc.log -----"
    tail -n 200 "$MOCK_HPC_LOG" || true
  fi
}

trap cleanup EXIT
trap on_error ERR

wait_for_url() {
  local url="$1"
  local label="$2"
  local timeout="$3"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout" ]; do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "[smoke] $label ready: $url"
      return 0
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  echo "[smoke] timeout waiting for $label at $url"
  return 1
}

record_failure() {
  local label="$1"
  local code="$2"
  local body="$3"

  local compact
  compact="$(printf '%s' "$body" | tr '\n' ' ' | tr '\r' ' ' | sed 's/[[:space:]]\+/ /g' | cut -c1-240)"

  local tag=""
  if printf '%s' "$compact" | grep -Eiq 'download|model|huggingface|weights|timeout|cuda|gpu|hpc|not loaded'; then
    tag=" [external-model-or-hpc]"
  fi

  FAIL_COUNT=$((FAIL_COUNT + 1))
  FAILURES+=("$label | status=$code$tag | body=$compact")
  echo "[smoke] fail: $label ($code)$tag"
}

request_endpoint() {
  local method="$1"
  local url="$2"
  local label="$3"
  local data="${4:-}"

  local tmp
  tmp="$(mktemp)"

  local code
  if [ -n "$data" ]; then
    code="$(curl -sS -o "$tmp" -w "%{http_code}" -X "$method" -H "content-type: application/json" -d "$data" "$url" || echo "000")"
  else
    code="$(curl -sS -o "$tmp" -w "%{http_code}" -X "$method" "$url" || echo "000")"
  fi

  local body
  body="$(cat "$tmp" 2>/dev/null || true)"
  rm -f "$tmp"

  SMOKE_LAST_CODE="$code"
  SMOKE_LAST_BODY="$body"

  if [[ "$code" =~ ^2[0-9][0-9]$ ]]; then
    echo "[smoke] pass: $label ($code)"
    return 0
  fi

  record_failure "$label" "$code" "$body"
  return 1
}

extract_eval_id() {
  local body="$1"
  local tmp
  tmp="$(mktemp)"
  printf '%s' "$body" > "$tmp"

  local eval_id
  eval_id="$("$PYTHON_BIN" - "$tmp" <<'PY'
import json
import sys

path = sys.argv[1]
try:
    with open(path) as f:
        data = json.load(f)
    print(data.get("eval_id", ""))
except Exception:
    print("")
PY
)"
  rm -f "$tmp"
  printf '%s' "$eval_id"
}

check_api_group() {
  local base="$1"
  local group="$2"

  request_endpoint GET "$base/api/health" "$group GET /api/health" || true
  request_endpoint GET "$base/api/models" "$group GET /api/models" || true
  request_endpoint GET "$base/api/datasets" "$group GET /api/datasets" || true
  request_endpoint GET "$base/api/hpc/status" "$group GET /api/hpc/status" || true
  request_endpoint GET "$base/api/eval/results" "$group GET /api/eval/results" || true

  request_endpoint POST "$base/api/eval/run" "$group POST /api/eval/run" '{"dataset_name":"msmarco-passage"}' || true
  if [[ "$SMOKE_LAST_CODE" =~ ^2[0-9][0-9]$ ]]; then
    local eval_id
    eval_id="$(extract_eval_id "$SMOKE_LAST_BODY")"
    if [ -n "$eval_id" ]; then
      request_endpoint GET "$base/api/eval/results/$eval_id" "$group GET /api/eval/results/{id}" || true
    else
      record_failure "$group parse eval_id from /api/eval/run" "parse" "$SMOKE_LAST_BODY"
    fi
  fi
}

echo "[smoke] root: $ROOT_DIR"

if ! command -v curl >/dev/null 2>&1; then
  echo "[smoke] error: curl is required"
  exit 1
fi

if [ "$USE_MOCK_HPC" = "1" ]; then
  echo "[smoke] starting mock HPC worker on $HOST:$MOCK_HPC_PORT"
  "$PYTHON_BIN" -m uvicorn backend.app.hpc.mock_worker:app \
    --host "$HOST" \
    --port "$MOCK_HPC_PORT" \
    >"$MOCK_HPC_LOG" 2>&1 &
  MOCK_HPC_PID=$!
  wait_for_url "http://$HOST:$MOCK_HPC_PORT/health" "mock-hpc" "$TIMEOUT_SECS"
  export IR_EVAL_HPC_WORKER_URL="http://$HOST:$MOCK_HPC_PORT"
fi

echo "[smoke] starting backend on $HOST:$BACKEND_PORT"
"$PYTHON_BIN" -m uvicorn backend.app.main:app \
  --host "$HOST" \
  --port "$BACKEND_PORT" \
  >"$BACKEND_LOG" 2>&1 &
BACKEND_PID=$!
wait_for_url "http://$HOST:$BACKEND_PORT/api/health" "backend" "$TIMEOUT_SECS"

case "$FRONTEND_MODE" in
  dev)
    echo "[smoke] starting frontend dev server on $HOST:$FRONTEND_PORT"
    VITE_API_PROXY_TARGET="http://$HOST:$BACKEND_PORT" \
      npm --prefix frontend run dev -- --host "$HOST" --port "$FRONTEND_PORT" --strictPort \
      >"$FRONTEND_LOG" 2>&1 &
    FRONTEND_PID=$!
    wait_for_url "http://$HOST:$FRONTEND_PORT/" "frontend" "$TIMEOUT_SECS"
    request_endpoint GET "http://$HOST:$FRONTEND_PORT/" "frontend GET /" || true
    ;;
  preview)
    echo "[smoke] building frontend for preview"
    npm --prefix frontend run build >"$FRONTEND_LOG" 2>&1
    echo "[smoke] starting frontend preview server on $HOST:$FRONTEND_PORT"
    npm --prefix frontend run preview -- --host "$HOST" --port "$FRONTEND_PORT" --strictPort \
      >>"$FRONTEND_LOG" 2>&1 &
    FRONTEND_PID=$!
    wait_for_url "http://$HOST:$FRONTEND_PORT/" "frontend" "$TIMEOUT_SECS"
    request_endpoint GET "http://$HOST:$FRONTEND_PORT/" "frontend GET /" || true
    ;;
  skip)
    echo "[smoke] skipping frontend startup (IR_EVAL_SMOKE_FRONTEND_MODE=skip)"
    ;;
  *)
    echo "[smoke] error: unsupported IR_EVAL_SMOKE_FRONTEND_MODE=$FRONTEND_MODE (use: dev|preview|skip)"
    exit 1
    ;;
esac

echo "[smoke] backend direct API checks"
check_api_group "http://$HOST:$BACKEND_PORT" "backend-direct"

if [ "$FRONTEND_MODE" = "dev" ]; then
  echo "[smoke] frontend proxy API checks"
  check_api_group "http://$HOST:$FRONTEND_PORT" "frontend-proxy"
else
  if [ "$REQUIRE_PROXY" = "1" ]; then
    echo "[smoke] FAIL: frontend proxy checks are required. Use IR_EVAL_SMOKE_FRONTEND_MODE=dev."
    exit 1
  fi
  echo "[smoke] skipped frontend proxy API checks (IR_EVAL_SMOKE_REQUIRE_PROXY=0)"
fi

if [ "$FAIL_COUNT" -gt 0 ]; then
  echo "[smoke] FAIL ($FAIL_COUNT endpoint checks failed):"
  for f in "${FAILURES[@]}"; do
    echo " - $f"
  done
  exit 1
fi

echo "[smoke] PASS (all endpoint checks succeeded)"
