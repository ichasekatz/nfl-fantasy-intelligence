"""Shared path resolution for API routers.

Reads DATA_DIR / REPORTS_DIR environment variables for production hosting.
Falls back to repo-relative paths for local development.
"""

from __future__ import annotations

import os
from pathlib import Path

_repo_root = Path(__file__).parents[4]

data_root = Path(os.environ.get("DATA_DIR", str(_repo_root / "data")))
reports_root = Path(os.environ.get("REPORTS_DIR", str(_repo_root / "reports" / "generated")))

processed_dir = data_root / "processed"
raw_dir = data_root / "raw"
