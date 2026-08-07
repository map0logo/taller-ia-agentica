#!/usr/bin/env python3
"""Análisis de Self-Consistency: compara tasas de éxito con y sin SC,
   visualiza el impacto por dificultad de tarea y por semilla."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import sys


def cargar_resultados_csv(directory: str) -> pd.DataFrame:
    """Carga el CSV de resultados más reciente del directorio."""
    files = glob.glob(os.path.join(directory, "*_results.csv"))
    if not files:
        raise FileNotFoundError(f"No se encontraron CSVs en {directory}/")
    latest = max(files, key=os.path.getmtime)
    return pd.read_csv(latest)


def comparar_self_consistency(dir_sin_sc: str = "evaluacion", dir_con_sc: str = "evaluacion_sc"):
    try:
        df_base = cargar_resultados_csv(dir_sin_sc)
        df_sc = cargar_resultados_csv(dir_con_sc)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        sys.exit(1)

    rate_base = df_base["correct"].mean()
    rate_sc = df_sc["correct"].mean()
    k_base = df_base["self_consistency_k"].iloc[0] if "self_consistency_k" in df_base.columns else 1
    k_sc = df_sc["self_consistency_k"].iloc[0] if "self_consistency_k" in df_sc.columns else 5

    print(f"Tasa sin SC (K={k_base}): {rate_base:.1%}")
    print(f"Tasa con SC (K={k_sc}): {rate_sc:.1%}")
    print(f"Mejora: {(rate_sc - rate_base)*100:+.1f} pp\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Por dificultad
    if "difficulty" in df_base.columns:
        diff_base = df_base.groupby("difficulty")["correct"].mean()
        diff_sc = df_sc.groupby("difficulty")["correct"].mean()
        order = ["easy", "medium", "hard"]
        diff_base = diff_base.reindex([o for o in order if o in diff_base.index])
        diff_sc = diff_sc.reindex([o for o in order if o in diff_sc.index])

        x = np.arange(len(diff_base))
        w = 0.35
        axes[0].bar(x - w/2, diff_base.values, w, label=f"Sin SC (K={k_base})", color="steelblue")
        axes[0].bar(x + w/2, diff_sc.values, w, label=f"Con SC (K={k_sc})", color="coral")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(diff_base.index)
        axes[0].set_ylabel("Tasa de éxito")
        axes[0].set_title("Por dificultad")
        axes[0].legend()
        axes[0].set_ylim(0, 1.05)
        axes[0].grid(alpha=0.3)

    # Por semilla
    per_seed_base = df_base.groupby("seed")["correct"].mean()
    per_seed_sc = df_sc.groupby("seed")["correct"].mean()
    axes[1].hist(per_seed_base, alpha=0.5, label=f"Sin SC (K={k_base})", bins=min(8, len(per_seed_base)))
    axes[1].hist(per_seed_sc, alpha=0.5, label=f"Con SC (K={k_sc})", bins=min(8, len(per_seed_sc)))
    axes[1].axvline(rate_base, color="steelblue", linestyle="--")
    axes[1].axvline(rate_sc, color="coral", linestyle="--")
    axes[1].set_xlabel("Tasa de éxito")
    axes[1].set_title("Distribución entre semillas")
    axes[1].legend()

    plt.tight_layout()
    output = "self_consistency_analysis.png"
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Gráfico guardado: {output}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Análisis Self-Consistency")
    parser.add_argument("--dir-base", default="evaluacion")
    parser.add_argument("--dir-sc", default="evaluacion_sc")
    args = parser.parse_args()
    comparar_self_consistency(args.dir_base, args.dir_sc)
