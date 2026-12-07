#!/usr/bin/env sh
# Polaris-Mist 1-Line Installer: installs `polaris-mist` CLI in an isolated uv tool env and enables Desktop Agent Shield.
set -eu

REPO_URL="${POLARIS_MIST_GIT_URL:-git+https://github.com/RightWayAI-Inc/Polaris-Mist.git}"

echo "🛡  Installing Polaris-Mist Desktop Agent Shield..."

if ! command -v uv >/dev/null 2>&1; then
  echo "📦 Installing uv package manager..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv tool install --force "$REPO_URL"
export PATH="$HOME/.local/bin:$PATH"

polaris-mist enable
