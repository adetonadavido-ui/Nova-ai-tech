"""Render entry point for the NOVA AI backend."""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from backend.main import app  # noqa: E402
