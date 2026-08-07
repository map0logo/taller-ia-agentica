#!/usr/bin/env python3
"""Fija todas las fuentes de aleatoriedad para reproducibilidad de experimentos."""

import random
import numpy as np


def set_seed(seed: int) -> int:
    """Fija semillas en random, numpy y (si disponible) torch.
    Retorna la semilla utilizada."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        print("torch no está instalado; se omite la fijación de semilla para torch.")
        pass

    return seed


if __name__ == "__main__":
    seed = 42
    set_seed(seed)
    print(f"Semilla global fijada: {seed}")
    print(f"  random: {random.random():.6f}")
    print(f"  numpy:  {np.random.random():.6f}")
    set_seed(seed)
    print(f"  (re-fijando semilla {seed})")
    print(f"  random: {random.random():.6f}  ← mismo valor = reproducible")
    print(f"  numpy:  {np.random.random():.6f}  ← mismo valor = reproducible")
