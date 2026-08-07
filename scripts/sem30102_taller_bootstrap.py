#!/usr/bin/env python3
"""Taller práctico de bootstrap: carga trazas de la Semana 2, calcula IC,
   visualiza la distribución bootstrap y compara dos variantes del agente."""

import json
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
import sys

from sem30101_bootstrap_functions import bootstrap_across_seeds, permutation_test


def cargar_resultados(traces_dir: str, prefijo: str = "exp_"):
    """Carga trazas JSON y construye matriz (semillas × tareas) de éxitos/fracasos."""
    files = glob.glob(os.path.join(traces_dir, f"{prefijo}*_task_*.json"))
    files = [f for f in files if "_summary" not in f]
    if not files:
        raise FileNotFoundError(f"No se encontraron trazas en {traces_dir}/ con prefijo '{prefijo}'")

    results: dict = {}
    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        seed = data.get("model", {}).get("seed", 0)
        task_id = data["task_id"]
        success = data.get("approved", False)
        results.setdefault(seed, {})[task_id] = 1 if success else 0

    seeds = sorted(results.keys())
    task_ids = sorted(list(results[seeds[0]].keys()))
    matrix = np.zeros((len(seeds), len(task_ids)))
    for i, seed in enumerate(seeds):
        for j, task in enumerate(task_ids):
            matrix[i, j] = results[seed].get(task, 0)

    return matrix, seeds, task_ids


def plot_bootstrap_distribution(boot_result: dict, title: str = "Distribución Bootstrap", output: str = None):
    """Visualiza la distribución bootstrap con IC."""
    fig, ax = plt.subplots(figsize=(10, 5))
    dist = np.array(boot_result.get("bootstrap_distribution", []))
    if len(dist) == 0:
        return

    ax.hist(dist, bins=40, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(boot_result.get("observed_rate", np.mean(dist)), color="red", linewidth=2,
               label=f"Media: {boot_result.get('observed_rate', 0):.1%}")
    ax.axvline(boot_result.get("ci_lower", 0), color="green", linestyle="--",
               label=f"IC inf: {boot_result.get('ci_lower', 0):.1%}")
    ax.axvline(boot_result.get("ci_upper", 0), color="green", linestyle="--",
               label=f"IC sup: {boot_result.get('ci_upper', 0):.1%}")
    ax.set_xlabel("Tasa de éxito")
    ax.set_ylabel("Frecuencia (remuestreos)")
    ax.set_title(title)
    ax.legend()

    if output:
        plt.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Gráfico guardado: {output}")
    plt.show()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Taller bootstrap")
    parser.add_argument("--traces-dir", default="traces")
    parser.add_argument("--prefijo", default="exp_")
    parser.add_argument("--traces-dir-2", default=None, help="Directorio alternativo para comparar dos agentes")
    args = parser.parse_args()

    try:
        matrix, seeds, tasks = cargar_resultados(args.traces_dir, args.prefijo)
        print(f"Trazas cargadas: {len(seeds)} semillas × {len(tasks)} tareas")

        boot = bootstrap_across_seeds(matrix, n_bootstrap=2000)
        print(f"\nTasa de éxito global: {boot['overall_rate']:.1%}")
        print(f"IC 95%: [{boot['ci_lower']:.1%}, {boot['ci_upper']:.1%}]")
        print(f"Tasas por semilla: {[f'{r:.1%}' for r in boot['per_seed_rates']]}")

        if args.traces_dir_2:
            matrix2, _, _ = cargar_resultados(args.traces_dir_2, args.prefijo)
            # Aplanar matrices para permutación
            flat1 = matrix.flatten()
            flat2 = matrix2.flatten()
            perm = permutation_test(flat1, flat2)
            print(f"\nComparación con {args.traces_dir_2}:")
            print(f"  Diferencia: {perm['observed_diff']:.1%}, p={perm['p_value']:.4f}")
            print(f"  Significativo: {perm['significant_at_5pct']}")

    except FileNotFoundError as e:
        print(f"❌ {e}")
        sys.exit(1)
