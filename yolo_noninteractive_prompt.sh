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

bash "$SCRIPT_DIR/ensure_yolo_prereqs.sh" --check-only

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

echo
echo "Running copilot --yolo -p ... (cwd: $SCRIPT_DIR)"
exec copilot --model gpt-5.4-mini --yolo \
 -p "$prompt"
