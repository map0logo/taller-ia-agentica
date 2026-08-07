#!/usr/bin/env python3
"""Muestreador de tokens con temperatura, top-p y top-k.
Ilustra los tres hiperparámetros que controlan la estocasticidad del LLM."""

import numpy as np


def softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 1e-9)
    exp_vals = np.exp(scaled - np.max(scaled))
    return exp_vals / exp_vals.sum()


def sample(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = None,
) -> int:
    """Muestrea un token a partir de logits dados, aplicando temperatura, top_p y top_k."""
    rng = np.random.default_rng(seed)
    probs = softmax_with_temperature(np.asarray(logits, dtype=np.float64), temperature)

    if top_k > 0:
        indices = np.argsort(probs)[-top_k:]
        mask = np.zeros_like(probs)
        mask[indices] = 1
        probs = probs * mask

    if top_p < 1.0:
        sorted_indices = np.argsort(probs)[::-1]
        cumulative = np.cumsum(probs[sorted_indices])
        cutoff = int(np.searchsorted(cumulative, top_p)) + 1
        mask = np.zeros_like(probs)
        mask[sorted_indices[:cutoff]] = 1
        probs = probs * mask

    probs = probs / probs.sum()
    return int(rng.choice(len(probs), p=probs))


if __name__ == "__main__":
    vocab = ["mean", "median", "mode", "std", "variance"]
    logits = np.array([10.0, 8.0, 3.0, 1.5, 0.5])

    print("=== Demostración del muestreador ===\n")
    print(f"Vocabulario: {vocab}")
    print(f"Logits:      {logits.tolist()}")

    configs = [
        {"T": 0.1, "top_p": 1.0, "top_k": 0, "label": "T=0.1 (casi determinista)"},
        {"T": 1.0, "top_p": 1.0, "top_k": 0, "label": "T=1.0 (estándar)"},
        {"T": 1.0, "top_p": 0.85, "top_k": 0, "label": "T=1.0, top_p=0.85 (nucleus)"},
        {"T": 1.0, "top_p": 1.0, "top_k": 2, "label": "T=1.0, top_k=2 (solo top 2)"},
        {"T": 2.0, "top_p": 1.0, "top_k": 0, "label": "T=2.0 (alta creatividad)"},
    ]

    for cfg in configs:
        print(f"\n--- {cfg['label']} ---")
        counts = {w: 0 for w in vocab}
        for _ in range(100):
            idx = sample(
                logits,
                temperature=cfg["T"],
                top_p=cfg["top_p"],
                top_k=cfg["top_k"],
                seed=None,
            )
            counts[vocab[idx]] += 1
        for word, cnt in counts.items():
            bar = "█" * (cnt // 2)
            print(f"  {word:<10}: {cnt:3d} {bar}")
