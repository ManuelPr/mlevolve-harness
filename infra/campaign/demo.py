"""Deterministic fixture for exercising real scheduling and client handoff."""
from pathlib import Path
import sys
import time

from .store import atomic_write

if __name__ == "__main__":
    delay = float(sys.argv[3])
    time.sleep(delay)
    atomic_write(Path(sys.argv[1]), {"metric": float(sys.argv[2]), "diagnostics": {"delay_s": delay}})
