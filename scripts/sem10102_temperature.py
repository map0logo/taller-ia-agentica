import numpy as np


def softmax_with_temperature(logits, temperature):
    """Aplica softmax con escala por temperatura."""
    scaled = np.array(logits) / temperature
    exp_vals = np.exp(scaled - np.max(scaled))  # estabilidad numérica
    return exp_vals / exp_vals.sum()


# Ejemplo: logits para tres tokens: "mean" (10), "median" (8), "mode" (3)
logits = [10.0, 8.0, 3.0]

for T in [0.1, 0.5, 1.0, 2.0]:
    probs = softmax_with_temperature(logits, T)
    print(f"T={T:.1f}: {probs.round(3)}")
