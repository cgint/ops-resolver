import sys
import os

# reliable way to get the bundled path
if getattr(sys, "frozen", False):
    # sys._MEIPASS is injected by PyInstaller at runtime.
    base_path = str(getattr(sys, "_MEIPASS", ""))
    
    # 1. Setup Tiktoken Cache
    # Point tiktoken to the bundled cache directory before any imports happen
    os.environ["TIKTOKEN_CACHE_DIR"] = os.path.join(base_path, "tiktoken_cache")
    
    # 2. Patch litellm tokenizer loading (if it fails to find the file in frozen mode)
    # We can pre-set the path if litellm supports env vars, but patching the resource loader 
    # is safer done via a small shim if needed. 
    # For now, let's rely on the fact that we can fix the path import issues by 
    # ensuring the resources are findable or just rely on the env var for tiktoken.
