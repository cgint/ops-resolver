#!/bin/bash
set -euo pipefail

# 1. Ensure tiktoken cache exists
mkdir -p tiktoken_cache
# SHA-1 for cl100k_base
CACHE_FILE="tiktoken_cache/9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
if [ ! -f "$CACHE_FILE" ]; then
    echo "Downloading cl100k_base.tiktoken..."
    curl -L -o "$CACHE_FILE" https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken
fi

# 2. Build
echo "Building binary..."
uv run pyinstaller --onefile \
  --runtime-hook src/runtime_hook.py \
  --hidden-import dspy \
  --hidden-import tiktoken_ext.openai_public \
  --hidden-import tiktoken_ext \
  --add-data "tiktoken_cache:tiktoken_cache" \
  --add-data ".venv/lib/python3.11/site-packages/litellm/litellm_core_utils/tokenizers:litellm/litellm_core_utils/tokenizers" \
  --add-data "web:web" \
  src/web_server.py

echo "Build complete. Output in dist/web_server"
