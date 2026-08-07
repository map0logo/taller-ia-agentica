#!/usr/bin/env python3
"""Genera 5 datasets CSV sintéticos con ground truth conocido para el mini-benchmark.
Cada dataset tiene propiedades controladas para verificar la salida del agente."""

import numpy as np
import pandas as pd
import os
import json
from datetime import datetime


def np_encoder(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def generate_all_datasets(output_dir: str = "datasets") -> str:
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    # ── Dataset 1: Edades por grupo ──
    n = 100
    df1 = pd.DataFrame(
        {
            "id": range(1, n + 1),
            "edad": np.round(rng.normal(28.4, 8.2, n), 1),
            "grupo": rng.choice(["A", "B", "C"], n),
        }
    )
    df1.to_csv(f"{output_dir}/edades_grupo.csv", index=False)
    gt1 = {
        "media": round(float(df1["edad"].mean()), 1),
        "mediana": round(float(df1["edad"].median()), 1),
        "std": round(float(df1["edad"].std()), 1),
    }
    print(
        f"  edades_grupo.csv: {n} filas, media={gt1['media']}, mediana={gt1['mediana']}, std={gt1['std']}"
    )

    # ── Dataset 2: Salud y hábitos ──
    n = 200
    horas_ejercicio = rng.uniform(0, 10, n)
    ruido = rng.normal(0, 5, n)
    presion_sistolica = 130 - 4.2 * horas_ejercicio + ruido

    df2 = pd.DataFrame(
        {
            "id": range(1, n + 1),
            "horas_ejercicio": np.round(horas_ejercicio, 1),
            "presion_sistolica": np.round(presion_sistolica, 0),
            "edad": rng.integers(20, 65, n),
            "genero": rng.choice(["M", "F"], n),
        }
    )
    df2.to_csv(f"{output_dir}/salud_habitos.csv", index=False)
    corr = df2["horas_ejercicio"].corr(df2["presion_sistolica"])
    from scipy import stats as sp_stats

    _, p_val = sp_stats.pearsonr(df2["horas_ejercicio"], df2["presion_sistolica"])
    print(
        f"  salud_habitos.csv: {n} filas, correlación={corr:.2f}, p_valor={p_val:.4f}"
    )

    # ── Dataset 3: Ventas regionales ──
    n = 500
    regiones = ["Norte", "Sur", "Este", "Oeste"]
    base_ventas = {"Norte": 4500, "Sur": 3200, "Este": 3800, "Oeste": 4100}
    df3 = pd.DataFrame(
        {
            "id": range(1, n + 1),
            "region": rng.choice(regiones, n),
            "producto": rng.choice(["A", "B", "C", "D"], n),
            "fecha": pd.date_range("2025-01-01", periods=n, freq="D"),
        }
    )
    df3["ventas"] = df3["region"].map(base_ventas) + rng.normal(0, 800, n)
    df3["ventas"] = df3["ventas"].clip(0).round(0)
    df3.to_csv(f"{output_dir}/ventas_regionales.csv", index=False)
    region_max = df3.groupby("region")["ventas"].mean().idxmax()
    print(f"  ventas_regionales.csv: {n} filas, región con mayor media: {region_max}")

    # ── Dataset 4: Tratamiento y control ──
    n_control, n_tratamiento = 40, 40
    control_resultados = rng.normal(50, 10, n_control)
    tratamiento_resultados = rng.normal(56, 10, n_tratamiento)

    df4 = pd.DataFrame(
        {
            "id": range(1, n_control + n_tratamiento + 1),
            "grupo": ["control"] * n_control + ["tratamiento"] * n_tratamiento,
            "resultado": np.round(
                np.concatenate([control_resultados, tratamiento_resultados]), 1
            ),
        }
    )
    df4.to_csv(f"{output_dir}/tratamiento_control.csv", index=False)
    t_stat, p_val2 = sp_stats.ttest_ind(tratamiento_resultados, control_resultados)
    print(
        f"  tratamiento_control.csv: {n_control + n_tratamiento} filas, t={t_stat:.2f}, p={p_val2:.3f}"
    )

    # ── Dataset 5: Datos climáticos ──
    fechas = pd.date_range("2025-01-01", periods=365, freq="D")
    estaciones = []
    for f in fechas:
        m = f.month
        if m in [12, 1, 2]:
            estaciones.append("Invierno")
        elif m in [3, 4, 5]:
            estaciones.append("Primavera")
        elif m in [6, 7, 8]:
            estaciones.append("Verano")
        else:
            estaciones.append("Otoño")

    temp_base = {"Invierno": 12, "Primavera": 20, "Verano": 31, "Otoño": 18}
    temperatura = [temp_base[e] + rng.normal(0, 3) for e in estaciones]
    humedad_base = {
        "Invierno": (80, 10),
        "Verano": (60, 8),
        "Primavera": (70, 9),
        "Otoño": (70, 9),
    }
    humedad = [
        rng.normal(hum[0], hum[1]) for hum in [humedad_base[e] for e in estaciones]
    ]

    df5 = pd.DataFrame(
        {
            "fecha": fechas,
            "temperatura": np.round(temperatura, 1),
            "humedad": np.round(humedad, 1),
            "precipitacion": np.round(np.abs(rng.normal(5, 3, 365)), 1),
            "estacion": estaciones,
        }
    )
    df5.to_csv(f"{output_dir}/datos_climaticos.csv", index=False)
    temp_corr = df5["temperatura"].corr(df5["humedad"])
    estacion_calida = df5.groupby("estacion")["temperatura"].mean().idxmax()
    temp_media = round(df5[df5["estacion"] == estacion_calida]["temperatura"].mean(), 1)
    print(
        f"  datos_climaticos.csv: 365 filas, corr temp/hum={temp_corr:.2f}, estación más cálida: {estacion_calida} ({temp_media}°C)"
    )

    # Guardar ground truth
    ground_truth = {
        "generated_at": datetime.now().isoformat(),
        "seed": 42,
        "tasks": {
            "task_001": {
                "media": gt1["media"],
                "mediana": gt1["mediana"],
                "std": gt1["std"],
            },
            "task_002": {
                "coef_correlacion": round(corr, 2),
                "p_valor": round(p_val, 4),
                "significativa": p_val < 0.05,
            },
            "task_003": {"region_mayor_media": region_max},
            "task_004": {
                "t_statistic": round(float(t_stat), 2),
                "p_value": round(float(p_val2), 3),
                "significant": p_val2 < 0.05,
            },
            "task_005": {
                "correlacion": round(temp_corr, 2),
                "estacion_mas_calida": estacion_calida,
                "media_temperatura_verano": temp_media,
            },
        },
    }
    with open(f"{output_dir}/_ground_truth.json", "w") as f:
        json.dump(ground_truth, f, indent=2, ensure_ascii=False, default=np_encoder)

    print(f"\nGround truth guardado en {output_dir}/_ground_truth.json")
    return f"{output_dir}/_ground_truth.json"


if __name__ == "__main__":
    print("Generando datasets sintéticos para el mini-benchmark...\n")
    gt_path = generate_all_datasets("datasets")
    print(f"\n✅ 5 datasets generados en 'datasets/'")
    print(f"📋 Ground truth verificado en {gt_path}")
