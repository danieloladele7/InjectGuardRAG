"""Deterministic seed utilities."""
from __future__ import annotations

import os
import random
import sys

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # Avoid importing torch in lightweight preprocessing scripts. If torch is
    # already loaded by the model runner, seed it; otherwise deterministic
    # generation remains controlled by do_sample=False/temperature=0.
    torch = sys.modules.get('torch')
    if torch is None:
        return
    try:
        torch.manual_seed(seed)
        if getattr(torch, 'cuda', None) is not None:
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
