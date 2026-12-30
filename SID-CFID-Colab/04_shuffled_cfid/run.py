"""Train with frequency-matched shuffled residual CFID codes."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from shared.train_tiger import main


if __name__ == "__main__":
    main("shuffled")
