import sys
from pathlib import Path


# Ensure src/ is importable for unit tests (modules are plain .py files, not a package).
_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))
