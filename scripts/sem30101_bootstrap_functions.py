#!/usr/bin/env python3
"""Funciones de inferencia estadística para evaluar agentes:
   Bootstrap para tasa de éxito, prueba de permutación para comparar dos agentes,
   descomposición de varianza y tamaño del efecto (Cohen's h)."""

import numpy as np
from typing import Dict, Any


def bootstrap_success_rate(
    results: np.ndarray,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """IC bootstrap para la tasa de éxito a partir de un vector binario de éxitos/fracasos."""
    rng = np.random.default_rng(seed)
    n = len(results)
    observed_rate = float(np.mean(results))

    bootstrap_rates = np.array([
        np.mean(rng.choice(results, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = (1 - confidence) / 2
    return {
        "observed_rate": observed_rate,
        "ci_lower": float(np.percentile(bootstrap_rates, alpha * 100)),
        "ci_upper": float(np.percentile(bootstrap_rates, (1 - alpha) * 100)),
        "bootstrap_mean": float(np.mean(bootstrap_rates)),
        "bootstrap_std": float(np.std(bootstrap_rates, ddof=1)),
        "n_samples": n,
        "n_bootstrap": n_bootstrap,
        "confidence": confidence,
        "bootstrap_distribution": bootstrap_rates.tolist(),
    }


def bootstrap_across_seeds(
    results_matrix: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """IC bootstrap agregando sobre múltiples semillas (matriz: seeds × tasks)."""
    rng = np.random.default_rng(seed)
    n_seeds, n_tasks = results_matrix.shape
    per_seed_rates = results_matrix.mean(axis=1)

    bootstrap_rates = np.array([
        per_seed_rates[rng.choice(n_seeds, size=n_seeds, replace=True)].mean()
        for _ in range(n_bootstrap)
    ])

    return {
        "overall_rate": float(per_seed_rates.mean()),
        "per_seed_rates": per_seed_rates.tolist(),
        "ci_lower": float(np.percentile(bootstrap_rates, 2.5)),
        "ci_upper": float(np.percentile(bootstrap_rates, 97.5)),
        "bootstrap_std": float(np.std(bootstrap_rates, ddof=1)),
    }


def permutation_test(
    results_a: np.ndarray,
    results_b: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Prueba de permutación unilateral: ¿la tasa de A es mayor que la de B?"""
    rng = np.random.default_rng(seed)
    observed_diff = float(np.mean(results_a) - np.mean(results_b))
    pooled = np.concatenate([results_a, results_b])
    n_a = len(results_a)

    perm_diffs = np.zeros(n_permutations)
    for i in range(n_permutations):
        rng.shuffle(pooled)
        perm_diffs[i] = float(np.mean(pooled[:n_a]) - np.mean(pooled[n_a:]))

    p_value = float(np.mean(perm_diffs >= observed_diff))
    return {
        "observed_diff": observed_diff,
        "p_value": p_value,
        "significant_at_5pct": p_value < 0.05,
        "permutation_mean": float(np.mean(perm_diffs)),
        "permutation_std": float(np.std(perm_diffs, ddof=1)),
    }


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h para diferencia entre dos proporciones."""
    return float(2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2))))


def variance_decomposition(results_matrix: np.ndarray) -> Dict[str, float]:
    """Descompone varianza entre semillas, entre tareas y residual."""
    n_seeds, n_tasks = results_matrix.shape
    grand_mean = results_matrix.mean()
    seed_means = results_matrix.mean(axis=1)
    task_means = results_matrix.mean(axis=0)

    ss_seeds = n_tasks * np.sum((seed_means - grand_mean) ** 2)
    ss_tasks = n_seeds * np.sum((task_means - grand_mean) ** 2)
    ss_total = np.sum((results_matrix - grand_mean) ** 2)
    ss_residual = ss_total - ss_seeds - ss_tasks
    total = ss_seeds + ss_tasks + ss_residual

    return {
        "var_seed_pct": float(ss_seeds / total * 100),
        "var_task_pct": float(ss_tasks / total * 100),
        "var_residual_pct": float(ss_residual / total * 100),
    }


if __name__ == "__main__":
    print("=== Demo: Bootstrap para tasa de éxito ===\n")
    results = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1])  # 8/10 = 80%
    boot = bootstrap_success_rate(results, n_bootstrap=2000)
    print(f"Tasa observada: {boot['observed_rate']:.1%}")
    print(f"IC 95%: [{boot['ci_lower']:.1%}, {boot['ci_upper']:.1%}]")
    print(f"Error estándar bootstrap: {boot['bootstrap_std']:.3f}")

    print("\n=== Demo: Prueba de permutación ===\n")
    a = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 0])  # 80%
    b = np.array([1, 0, 1, 1, 0, 0, 1, 1, 0, 1])  # 60%
    test = permutation_test(a, b)
    print(f"Diferencia observada: {test['observed_diff']:.1%}")
    print(f"p-valor (unilateral): {test['p_value']:.4f}")
    print(f"Significativo al 5%: {test['significant_at_5pct']}")
    print(f"Cohen's h: {cohens_h(0.8, 0.6):.3f}")
