#!/bin/bash

if [ -f .env ]; then
    echo "Sourcing .env file ..."
    set -a
    source .env
    set +a
fi

missing_env_vars=()
[ -z "$GENIE_KEY" ] && missing_env_vars+=("GENIE_KEY")
[ -z "$ATTL_EMAIL" ] && missing_env_vars+=("ATTL_EMAIL")
[ -z "$ATTL_KEY" ] && missing_env_vars+=("ATTL_KEY")

if [ ${#missing_env_vars[@]} -gt 0 ]; then
    echo "Missing required env vars (${missing_env_vars[*]}). See .env.example"
    exit 1
fi

echo
echo "Checking required tools ..."
missing_required_tools=()
required_brew_formulas=()
required_brew_casks=()
for tool in copilot gcloud kubectl uv glab rg; do
    if command -v "$tool" > /dev/null 2>&1; then
        echo "  🟢 $tool"
    else
        echo "  🔴 $tool"
        missing_required_tools+=("$tool")
        case "$tool" in
            copilot)
                required_brew_casks+=("copilot-cli")
                ;;
            gcloud)
                required_brew_casks+=("gcloud-cli")
                ;;
            kubectl)
                required_brew_formulas+=("kubernetes-cli")
                ;;
            uv)
                required_brew_formulas+=("uv")
                ;;
            glab)
                required_brew_formulas+=("glab")
                ;;
            rg)
                required_brew_formulas+=("ripgrep")
                ;;
        esac
    fi
done

if [ ${#missing_required_tools[@]} -gt 0 ]; then
    echo "Missing required tools (${missing_required_tools[*]}). Please install them first..."
    echo
    if [ ${#required_brew_formulas[@]} -gt 0 ] || [ ${#required_brew_casks[@]} -gt 0 ]; then
        read -p "Type 'install' to install missing Homebrew tools: " action
        if [ "$action" = "install" ]; then
            if [ ${#required_brew_formulas[@]} -gt 0 ]; then
                brew install "${required_brew_formulas[@]}" || exit 1
            fi
            if [ ${#required_brew_casks[@]} -gt 0 ]; then
                brew install --cask "${required_brew_casks[@]}" || exit 1
            fi
        else
            exit 1
        fi
    else
        exit 1
    fi
fi

echo
echo "What i am able to do ... see my skills in directory .github/skills/ ..."
grep -rh "description" .github/skills/ | sed 's/description:/ -> /' | sort -u

echo
echo "Press Enter to continue or Ctrl-C to stop..."
read -r
echo

echo "Starting the ops handler ..."
copilot --model gpt-5.2 --yolo \
 -i "List open opsgenie alerts. Add important details from the alert. include assignee, state and infos from notes if present."