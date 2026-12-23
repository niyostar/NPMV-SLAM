# Modified for npmvslam. See NOTICE for attribution and changes.
"""Project-local Windows Python dependencies. No global PATH changes."""
import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "vendor"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TORCH_HOME", str(_root / "vendor" / "torch-cache"))
