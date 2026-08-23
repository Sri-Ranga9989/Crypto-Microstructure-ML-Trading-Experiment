"""Deterministic seed manager for research reproducibility."""

import os
import random
import numpy as np


def set_seed(seed: int = 42) -> int:
    """
    Set global random seeds for Python, NumPy, and environment variables.
    
    Args:
        seed: Integer random seed.
        
    Returns:
        The seed integer set.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    return seed
