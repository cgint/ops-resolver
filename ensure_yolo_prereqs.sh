#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="check-only"
PRINT_EMOJI=0
CHECK_ENV_VARS=0

for arg in "$@"; do
    case "$arg" in
        --install)
            MODE="install"
            ;;
        --check-only)
            MODE="check-only"
            ;;
        --emoji-status)
            PRINT_EMOJI=1
            ;;
        --check-env-vars)
            CHECK_ENV_VARS=1
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 1
            ;;
    esac
done

if [ -f "$SCRIPT_DIR/.env" ]; then
    if [ "$PRINT_EMOJI" -eq 1 ]; then
        echo "Sourcing .env file ..."
    fi
    set -a
    # shellcheck source=/dev/null
    source "$SCRIPT_DIR/.env"
    set +a
fi

if [ "$CHECK_ENV_VARS" -eq 1 ]; then
    echo
    echo "Checking environment variables ..."
    missing_env_vars=()
    for var in GENIE_KEY ATTL_EMAIL ATTL_KEY; do
        if [ -n "${!var:-}" ]; then
            if [ "$PRINT_EMOJI" -eq 1 ]; then
                echo "  🟢 $var"
            else
                echo "  OK $var"
            fi
        else
            if [ "$PRINT_EMOJI" -eq 1 ]; then
                echo "  🔴 $var"
            else
                echo "  MISSING $var"
            fi
            missing_env_vars+=("$var")
        fi
    done

    if [ ${#missing_env_vars[@]} -gt 0 ]; then
        echo "Missing env vars (${missing_env_vars[*]}). See file .env.example for instructions on how to get them."
        echo
        if [ -f "$SCRIPT_DIR/.env.example" ]; then
            echo " -- example .env file --"
            cat "$SCRIPT_DIR/.env.example"
            echo " ------------------------"
            echo
        fi
        exit 1
    fi
fi

echo
echo "Checking required tools ..."
missing_required_tools=()
required_brew_formulas=()
required_brew_casks=()
for tool in copilot gcloud kubectl uv glab rg; do
    if command -v "$tool" > /dev/null 2>&1; then
        if [ "$PRINT_EMOJI" -eq 1 ]; then
            echo "  🟢 $tool"
        else
            echo "  OK $tool"
        fi
    else
        if [ "$PRINT_EMOJI" -eq 1 ]; then
            echo "  🔴 $tool"
        else
            echo "  MISSING $tool"
        fi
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
    if [ "$MODE" = "install" ]; then
        echo "Missing required tools (${missing_required_tools[*]}). Please install them first..."
        echo
        if [ ${#required_brew_formulas[@]} -gt 0 ] || [ ${#required_brew_casks[@]} -gt 0 ]; then
            read -p "Type 'install' to install missing Homebrew tools: " action
            if [ "$action" = "install" ]; then
                if [ ${#required_brew_formulas[@]} -gt 0 ]; then
                    brew install "${required_brew_formulas[@]}"
                fi
                if [ ${#required_brew_casks[@]} -gt 0 ]; then
                    brew install --cask "${required_brew_casks[@]}"
                fi
            else
                exit 1
            fi
        else
            exit 1
        fi
    else
        echo "Missing required tools: ${missing_required_tools[*]}" >&2
        echo "Install them (e.g. Homebrew cask copilot-cli, kubernetes-cli, etc.) and retry." >&2
        exit 1
    fi
fi
