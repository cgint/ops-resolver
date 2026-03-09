#!/bin/bash
# Required: GENIE_KEY (OpsGenie), ATTL_EMAIL, ATTL_KEY (Confluence)
# either in environment vars or .env file

# Source .env file if it exists in the current directory.
# See .env.example for a sample.
if [ -f .env ]; then
    echo "Sourcing .env file"
    set -a
    source .env
    set +a
else
    echo "No .env file found"
    echo "Required environment variables not set"
    exit 1
fi

if [ -z "$GENIE_KEY" ] || [ -z "$ATTL_EMAIL" ] || [ -z "$ATTL_KEY" ]; then
    echo "Required environment variables not set. Neither in environment vars nor .env file."
    exit 1
fi

copilot --yolo \
 -i "list open opsgenie alerts. Add important details from the alert. include assignee, state and infos from notes if present."