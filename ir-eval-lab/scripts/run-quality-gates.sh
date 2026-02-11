#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[gates] root: $ROOT_DIR"

if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
else
  PYTHON_BIN="python3"
fi

if ! "$PYTHON_BIN" -m ruff --version >/dev/null 2>&1; then
  echo "[gates] missing: ruff"
  echo "[gates] run: bash scripts/setup-dependencies.sh"
  exit 1
fi

if ! "$PYTHON_BIN" -m pytest --version >/dev/null 2>&1; then
  echo "[gates] missing: pytest"
  echo "[gates] run: bash scripts/setup-dependencies.sh"
  exit 1
fi

echo "[gates] ruff"
"$PYTHON_BIN" -m ruff check .

echo "[gates] unit tests"
"$PYTHON_BIN" -m pytest tests/unit -v --tb=short -m "not gpu"

COVERAGE_GAP_COUNT=0

for suite in interface integration e2e performance; do
  SUITE_DIR="tests/$suite"
  if [ -d "$SUITE_DIR" ]; then
    if find "$SUITE_DIR" -type f \( -name "test_*.py" -o -name "*_test.py" \) | grep -q .; then
      echo "[gates] $suite tests"
      "$PYTHON_BIN" -m pytest "$SUITE_DIR" -v --tb=short -m "not gpu"
    else
      echo "[gates] fail: required suite $SUITE_DIR exists but has no test files"
      COVERAGE_GAP_COUNT=$((COVERAGE_GAP_COUNT + 1))
    fi
  else
    echo "[gates] fail: required suite $SUITE_DIR is missing"
    COVERAGE_GAP_COUNT=$((COVERAGE_GAP_COUNT + 1))
  fi
done

if [ -f "frontend/package.json" ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "[gates] frontend build"
    npm --prefix frontend run build
  else
    echo "[gates] fail: npm not found, cannot run required frontend build"
    COVERAGE_GAP_COUNT=$((COVERAGE_GAP_COUNT + 1))
  fi
fi

if [ "$COVERAGE_GAP_COUNT" -gt 0 ]; then
  echo "[gates] FAIL: $COVERAGE_GAP_COUNT required suite/build checks missing"
  exit 1
fi

echo "[gates] complete"
