#!/usr/bin/env bash
# Non-interactive ops-resolver entry for agents, CI, or one-off scripts.
# Runs GitHub Copilot CLI with --yolo and -p/--prompt. Does NOT pass --model;
# the model comes from Copilot defaults (~/.copilot, subscription, account).
#
# Contrast: yolo_opsgenie_opshandler_start.sh is interactive (Enter prompt, fixed
# OpsGenie instruction, optional Homebrew install prompts).
#
# Usage (from any directory):
#   /path/to/ops-resolver/yolo_noninteractive_prompt.sh "Question for ops-resolver"
#   /path/to/ops-resolver/yolo_noninteractive_prompt.sh -- multi word prompt here
#
# Optional: source .env in this repo (GENIE_KEY, ATTL_*) if your skills need them.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -f .env ]; then
    set -a
    # shellcheck source=/dev/null
    source .env
    set +a
fi

usage() {
    echo "Usage: $0 [--] <prompt words...>" >&2
    echo "Runs: copilot --yolo -p \"<prompt>\" (no --model; Copilot default applies)." >&2
}

if [ $# -eq 0 ]; then
    usage
    exit 1
fi
if [ "${1:-}" = "--" ]; then
    shift
fi
if [ $# -eq 0 ]; then
    usage
    exit 1
fi
prompt="$*"

echo "Checking required tools ..."
missing_required_tools=()
for tool in copilot gcloud kubectl uv glab rg; do
    if command -v "$tool" > /dev/null 2>&1; then
        echo "  OK $tool"
    else
        echo "  MISSING $tool"
        missing_required_tools+=("$tool")
    fi
done

if [ ${#missing_required_tools[@]} -gt 0 ]; then
    echo "Missing required tools: ${missing_required_tools[*]}" >&2
    echo "Install them (e.g. Homebrew cask copilot-cli, kubernetes-cli, etc.) and retry." >&2
    exit 1
fi

echo
echo "Running copilot --yolo -p ... (cwd: $SCRIPT_DIR)"
exec copilot --yolo -p "$prompt"
