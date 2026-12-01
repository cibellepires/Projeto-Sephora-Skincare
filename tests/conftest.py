import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.data import splits_from_frames  # noqa: E402
from src.training.synthetic import make_synthetic_frames  # noqa: E402


@pytest.fixture(scope="session")
def splits():
    """Partições sintéticas pequenas no formato de P1."""
    return splits_from_frames(make_synthetic_frames(n_train=300, n_val=100, n_test=100, seed=0))
