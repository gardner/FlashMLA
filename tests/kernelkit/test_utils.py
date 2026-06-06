import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernelkit.utils import set_random_seed


def test_set_random_seed_accepts_negative_seed() -> None:
    set_random_seed(-1)

    first_python = random.random()
    first_numpy = np.random.randint(0, 2**31)
    first_torch = torch.randint(0, 2**31, (1,)).item()

    set_random_seed(-1)

    assert random.random() == first_python
    assert np.random.randint(0, 2**31) == first_numpy
    assert torch.randint(0, 2**31, (1,)).item() == first_torch
