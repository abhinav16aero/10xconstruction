import os
import random
from pathlib import Path

import numpy as np
import torch


# Keep HF cache local/writable to avoid permission errors on shared systems.
DEFAULT_HF_HOME = Path("hf_cache")
os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
os.environ.setdefault("TRANSFORMERS_CACHE", str(DEFAULT_HF_HOME))


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
