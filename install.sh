#!/usr/bin/env sh
# Polaris-Mist Universal 1-Line Installer (https://getpolaris.us/mist.sh)
# Wires Claude Code, OpenAI Codex, Antigravity, Cursor & Aider into the local 127.0.0.1:8787
# reversible privacy enclave (Local Redact -> Cloud Blind Compute -> 0-Residue Local Restore).
set -eu

REPO_URL="${POLARIS_MIST_GIT_URL:-git+https://github.com/RightWayAI-Inc/Polaris-Mist.git}"
LOCAL_BIN="$HOME/.local/bin"
mkdir -p "$LOCAL_BIN"
export PATH="$LOCAL_BIN:/opt/homebrew/bin:/usr/local/bin:$PATH"

echo ""
echo "≋  Polaris-Mist · Installing On-Device Reversible Privacy Enclave..."
echo "   Local Redact -> Cloud Blind Compute -> 100% Local Plaintext Restore (0 B Secret Egress)"
echo ""

INSTALLED_VIA_EXISTING=0
for PY_CAND in /opt/homebrew/bin/python3 /usr/local/bin/python3 "$(command -v python3 2>/dev/null || true)"; do
  if [ -n "$PY_CAND" ] && [ -x "$PY_CAND" ]; then
    if "$PY_CAND" -c 'import sys, torch; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
      VENV_DIR="$HOME/.polaris-mist-env"
      echo "⚡ Found local Python >=3.10 with PyTorch ($PY_CAND) — creating fast shared enclave env..."
      "$PY_CAND" -m venv --system-site-packages "$VENV_DIR"
      "$VENV_DIR/bin/pip" install -q --upgrade "transformers>=4.48.0" "huggingface_hub>=0.26.0" "safetensors>=0.4.3" "cryptography>=42.0.0" "httpx>=0.27.0" "starlette>=0.40.0" "uvicorn>=0.30.0" "zstandard>=0.22.0"
      "$VENV_DIR/bin/pip" install -q --upgrade --no-deps "$REPO_URL"
      ln -sf "$VENV_DIR/bin/polaris-mist" "$LOCAL_BIN/polaris-mist"
      ln -sf "$VENV_DIR/bin/polaris-mist" "$LOCAL_BIN/mist"
      INSTALLED_VIA_EXISTING=1
      break
    fi
  fi
done

if [ "$INSTALLED_VIA_EXISTING" -eq 0 ]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "📦 Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  echo "📦 Installing polaris-mist CLI & local enclave runtime..."
  uv tool install --force "$REPO_URL"
  if [ -x "$LOCAL_BIN/polaris-mist" ]; then
    ln -sf "$LOCAL_BIN/polaris-mist" "$LOCAL_BIN/mist"
  fi
fi

echo "🚀 Starting local Polaris-Mist-1B daemon (127.0.0.1:8787) & auto-wiring installed AI coding agents..."
"$LOCAL_BIN/polaris-mist" enable --auto-open

echo ""
echo "✅ Polaris-Mist is LIVE at http://127.0.0.1:8787/"
echo "   • Live 3-Column Wire Diff & Org Dictionary : http://127.0.0.1:8787/"
echo "   • CLI shortcuts                            : mist status | mist watch | mist report --ciso"
