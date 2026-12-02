#!/usr/bin/env bash
set -e

# ==============================================================================
# One-Click Kaggle Workspace Launcher for wdb-bot
# Usage:
#   VSCODE_PASS="my_password" bash scripts/setup_kaggle.sh
# Optional GitHub auth for pushing commits:
#   VSCODE_PASS="my_password" GH_TOKEN="ghp_xxx" bash scripts/setup_kaggle.sh
# ==============================================================================

REPO_DIR="/kaggle/working/wdb-bot"
VSCODE_PASS="${VSCODE_PASS:-wdb-dev-pass}"
PORT="${PORT:-8080}"

echo "==> [1/5] Checking code-server installation..."
if ! command -v code-server &> /dev/null; then
    curl -fsSL https://code-server.dev | sh
else
    echo "    code-server already installed."
fi

echo "==> [2/5] Checking cloudflared installation..."
if ! command -v cloudflared &> /dev/null; then
    wget -q https://github.com -O /usr/local/bin/cloudflared
    chmod +x /usr/local/bin/cloudflared
else
    echo "    cloudflared already installed."
fi

echo "==> [3/5] Verifying Python 3.11 compatibility for wdb_engine..."
if ! command -v python3.11 &> /dev/null; then
    echo "    Python 3.11 not found as default; installing via apt..."
    apt-get update -qq && apt-get install -y -qq python3.11 python3.11-venv python3-pip
fi

if [ ! -d "$REPO_DIR/.venv311" ]; then
    echo "    Creating Python 3.11 virtual environment..."
    python3.11 -m venv "$REPO_DIR/.venv311"
    "$REPO_DIR/.venv311/bin/pip" install --upgrade pip -q
    "$REPO_DIR/.venv311/bin/pip" install numpy torch -q
else
    echo "    Existing .venv311 found."
fi

echo "==> [4/5] Configuring Git (if GH_TOKEN is provided)..."
if [ -n "$GH_TOKEN" ]; then
    git -C "$REPO_DIR" config user.name "Aethy-Niedlich"
    git -C "$REPO_DIR" remote set-url origin "https://${GH_TOKEN}@://github.com"
    echo "    Git remote configured with token."
fi

echo "==> [5/5] Starting code-server on port ${PORT}..."
pkill -f "code-server" || true
PASSWORD="$VSCODE_PASS" code-server --bind-addr "127.0.0.1:${PORT}" "$REPO_DIR" > /tmp/code-server.log 2>&1 &
sleep 2

echo "=================================================================="
echo " VS Code Password : $VSCODE_PASS"
echo " Activate Py3.11  : source .venv311/bin/activate"
echo " Run Training     : PYTHONPATH=python python -m wdb.main"
echo "=================================================================="
echo "Opening Cloudflare Tunnel (click the *.trycloudflare.com URL below):"
echo ""

cloudflared tunnel --url "http://127.0.0.1:${PORT}"
