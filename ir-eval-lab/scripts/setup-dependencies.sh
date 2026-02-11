#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[deps] root: $ROOT_DIR"

PYTHON_BIN=""
if command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="python3.12"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "[deps] error: python3.12 or python3 is required"
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[deps] creating venv with $PYTHON_BIN"
  "$PYTHON_BIN" -m venv .venv
else
  echo "[deps] using existing .venv"
fi

VENV_PY=".venv/bin/python"
VENV_PIP=".venv/bin/pip"

echo "[deps] upgrading pip/setuptools/wheel"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

if [ -f "requirements.txt" ]; then
  echo "[deps] installing python deps from requirements.txt"
  "$VENV_PIP" install -r requirements.txt
fi

if [ -f "frontend/package.json" ]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "[deps] error: npm is required for frontend dependencies"
    exit 1
  fi
  if [ -f "frontend/package-lock.json" ]; then
    echo "[deps] installing frontend deps with npm ci"
    npm --prefix frontend ci
  else
    echo "[deps] installing frontend deps with npm install"
    npm --prefix frontend install
  fi
fi

echo "[deps] verification"
"$VENV_PY" -m pip --version
"$VENV_PY" -m pytest --version
"$VENV_PY" -m ruff --version
if [ -f "frontend/package.json" ]; then
  npm --prefix frontend --version
fi

echo "[deps] done"
echo "[deps] activate manually if needed: source .venv/bin/activate"
