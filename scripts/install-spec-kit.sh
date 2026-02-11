#!/usr/bin/env bash
set -euo pipefail

SPEC_KIT_GIT_URL="git+https://github.com/github/spec-kit.git"

echo "[spec-kit] Installing Spec Kit CLI..."

if command -v uv >/dev/null 2>&1; then
  echo "[spec-kit] Using uv"
  uv tool install specify-cli --from "${SPEC_KIT_GIT_URL}"
elif command -v pipx >/dev/null 2>&1; then
  echo "[spec-kit] Using pipx"
  pipx install --force "${SPEC_KIT_GIT_URL}"
else
  echo "[spec-kit] uv/pipx not found; using user-level pip install"
  python3 -m pip install --user --upgrade "${SPEC_KIT_GIT_URL}"

  USER_BIN="$(python3 -c 'import site, os; print(os.path.join(site.USER_BASE, "bin"))')"
  if [[ ":${PATH}:" != *":${USER_BIN}:"* ]]; then
    echo "[spec-kit] Add to your shell profile:"
    echo "export PATH=\"${USER_BIN}:\$PATH\""
  fi
fi

if command -v specify >/dev/null 2>&1; then
  echo "[spec-kit] Installed. Try: specify --help"
else
  echo "[spec-kit] Install finished, but 'specify' is not on PATH in this shell yet."
  echo "[spec-kit] Open a new terminal or reload your shell, then run: specify --help"
fi
