#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/ensure_yolo_prereqs.sh" --install --emoji-status --check-env-vars

echo
echo "What i am able to do ... see my skills in directory .github/skills/ ..."
grep -rh "description" .github/skills/ | sed 's/description:/ -> /' | sort -u

echo
echo "Press Enter to continue or Ctrl-C to stop..."
read -r
echo

echo "Starting the ops handler ..."
exec copilot --model gpt-5.4-mini --yolo \
 -i "List open opsgenie alerts. Add important details from the alert. include assignee, state and infos from notes if present."