#!/bin/bash

if [ -f .env ]; then
    echo "Sourcing .env file ..."
    set -a
    source .env
    set +a
fi

if [ -z "$GENIE_KEY" ] || [ -z "$ATTL_EMAIL" ] || [ -z "$ATTL_KEY" ]; then
    echo "Missing required env vars (GENIE_KEY, ATTL_EMAIL, ATTL_KEY). See .env.example"
    exit 1
fi

copilot --yolo \
 -i "list open opsgenie alerts. Add important details from the alert. include assignee, state and infos from notes if present."