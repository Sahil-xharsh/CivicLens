"""Run the local CivicLens text API."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402


if __name__ == "__main__":
    uvicorn.run("civiclens.api:app", host="127.0.0.1", port=8000, reload=False)
