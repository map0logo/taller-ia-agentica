#!/usr/bin/env python3
"""Comparativa entre esquemas de revisión: LangGraph vs AG2.
   Carga los summaries de ambos frameworks y compara tasas de aprobación."""

import json
import glob
import os
import sys
from typing import Optional, Dict, Any


def cargar_summary(directory: str, framework: str) -> Optional[Dict[str, Any]]:
    """Carga el archivo summary más reciente del directorio de trazas."""
    files = glob.glob(os.path.join(directory, "*_summary.json"))
    if not files:
        print(f"⚠️ No se encontraron summaries en {directory}/")
        return None
    latest = max(files, key=os.path.getmtime)
    with open(latest, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["_framework"] = framework
    data["_source_file"] = latest
    return data


def comparar(dir_langgraph: str = "traces", dir_ag2: str = "traces_ag2"):
    lg = cargar_summary(dir_langgraph, "LangGraph")
    ag = cargar_summary(dir_ag2, "AG2")
    if not lg and not ag:
        print("❌ No se encontraron resultados en ninguno de los directorios.")
        return

    print(f"\n{'='*60}")
    print("COMPARATIVA DE ESQUEMAS DE REVISIÓN")
    print(f"{'='*60}")

    for data in [lg, ag]:
        if data:
            framework = data["_framework"]
            total = data.get("total_tasks", 0)
            approved = data.get("approved_tasks", data.get("approved", 0))
            rate = approved / total * 100 if total > 0 else 0
            print(f"\n{framework}:")
            print(f"  Archivo: {data.get('_source_file', '?')}")
            print(f"  Tareas: {total}")
            print(f"  Aprobadas: {approved} ({rate:.1f}%)")

    if lg and ag:
        total_lg = lg.get("total_tasks", 0)
        total_ag = ag.get("total_tasks", 0)
        approved_lg = lg.get("approved_tasks", lg.get("approved", 0))
        approved_ag = ag.get("approved_tasks", ag.get("approved", 0))
        rate_lg = approved_lg / total_lg * 100 if total_lg > 0 else 0
        rate_ag = approved_ag / total_ag * 100 if total_ag > 0 else 0
        diff = abs(rate_lg - rate_ag)
        print(f"\nDiferencia en tasa de aprobación: {diff:.1f} pp")
        if diff < 10:
            print("→ Resultados consistentes entre frameworks (diferencia < 10 pp)")
        else:
            print("→ Discrepancia significativa. Revisar diferencias cualitativas.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Comparar LangGraph vs AG2")
    parser.add_argument("--langgraph-dir", default="traces")
    parser.add_argument("--ag2-dir", default="traces_ag2")
    args = parser.parse_args()
    comparar(args.langgraph_dir, args.ag2_dir)
