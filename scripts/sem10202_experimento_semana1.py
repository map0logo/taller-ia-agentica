#!/usr/bin/env python3
"""Experimento completo de estocasticidad - Semana 1.
Ejecuta el mismo prompt con diferentes temperaturas y semillas,
recolecta las salidas y las guarda en un CSV para análisis posterior."""

import requests
import json
import time
import pandas as pd
import re
import subprocess
import os
import sys
from datetime import datetime
from typing import Dict, Any, Optional


# ── 1. Cliente Ollama ────────────────────────────────────────────
class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

    def generate(
        self,
        prompt: str,
        model: str = "qwen3:8b",
        temperature: float = 0.0,
        seed: int = 42,
        top_p: float = 0.95,
        top_k: int = 40,
        max_tokens: int = 512,
    ) -> Dict[str, Any]:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "top_p": top_p,
                "top_k": top_k,
                "num_predict": max_tokens,
            },
        }
        start = time.time()
        resp = self.session.post(
            f"{self.base_url}/api/generate", data=json.dumps(payload)
        )
        elapsed = time.time() - start
        if resp.status_code != 200:
            raise RuntimeError(f"Error {resp.status_code}: {resp.text}")
        result = resp.json()
        result["_request_time_sec"] = elapsed
        return result


# ── 2. Extracción de estadísticas ─────────────────────────────────
def extraer_estadisticas(texto: str) -> Dict[str, Optional[float]]:
    resultados: Dict[str, Optional[float]] = {
        "media": None,
        "mediana": None,
        "moda": None,
    }
    patrones = {
        "media": r"(?:Media|media|mean)\s*[=:≈]\s*(\d+\.?\d*)",
        "mediana": r"(?:Mediana|mediana|median)\s*[=:≈]\s*(\d+\.?\d*)",
        "moda": r"(?:Moda|moda|mode)\s*[=:≈]\s*(\d+\.?\d*)",
    }
    for clave, patron in patrones.items():
        match = re.search(patron, texto)
        if match:
            try:
                resultados[clave] = float(match.group(1))
            except ValueError:
                pass
    return resultados


# ── 3. Configuración ─────────────────────────────────────────────
PROMPT_BASE = """Eres un asistente estadístico. Dado el siguiente dataset de edades,
calcula la media, mediana y moda.

Datos: [23, 25, 28, 30, 22, 25, 27, 29, 31, 25, 24, 26, 28, 27, 30, 25]

Formato de salida deseado (estricto):
Media: [valor]
Mediana: [valor]
Moda: [valor]
"""

TEMPERATURAS = [0.0, 0.3, 0.7, 1.0, 1.5]
SEMILLAS = [42, 123, 456, 789]
MODELO = "qwen3:8b"


def main():
    print("Iniciando experimento de estocasticidad")
    print(f"Modelo: {MODELO}")
    print(f"Ejecuciones totales: {len(TEMPERATURAS) * len(SEMILLAS)}\n")

    try:
        cliente = OllamaClient()
    except requests.ConnectionError:
        print("❌ No se pudo conectar con Ollama. Ejecuta 'ollama serve' primero.")
        sys.exit(1)

    experimentos = []
    total = len(TEMPERATURAS) * len(SEMILLAS)
    idx = 0

    for temp in TEMPERATURAS:
        for seed in SEMILLAS:
            idx += 1
            try:
                resultado = cliente.generate(
                    prompt=PROMPT_BASE, model=MODELO, temperature=temp, seed=seed
                )
                texto = resultado["response"]
                stats = extraer_estadisticas(texto)

                experimentos.append(
                    {
                        "temperatura": temp,
                        "semilla": seed,
                        "respuesta": texto,
                        "longitud_palabras": len(texto.split()),
                        "longitud_caracteres": len(texto),
                        "tokens_generados": resultado.get("eval_count", 0),
                        "tiempo_seg": resultado["_request_time_sec"],
                        "media_extraida": stats["media"],
                        "mediana_extraida": stats["mediana"],
                        "moda_extraida": stats["moda"],
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                print(f"  [{idx}/{total}] T={temp} seed={seed} ✓")

            except Exception as e:
                print(f"  [{idx}/{total}] T={temp} seed={seed} ⚠️ {e}")
                experimentos.append(
                    {
                        "temperatura": temp,
                        "semilla": seed,
                        "respuesta": f"ERROR: {e}",
                        "longitud_palabras": -1,
                        "longitud_caracteres": -1,
                        "tokens_generados": -1,
                        "tiempo_seg": -1,
                        "media_extraida": None,
                        "mediana_extraida": None,
                        "moda_extraida": None,
                        "timestamp": datetime.now().isoformat(),
                    }
                )

    df = pd.DataFrame(experimentos)
    csv_path = "resultados_estocasticidad.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\n✅ {len(df)} registros guardados en '{csv_path}'")

    # Digest del modelo
    try:
        output = subprocess.check_output(["ollama", "list"], text=True)
        with open("model_digest.txt", "w") as f:
            f.write(f"Modelo: {MODELO}\n{output}\nFecha: {datetime.now()}")
        print("📁 Digest del modelo guardado en 'model_digest.txt'")
    except Exception:
        print("⚠️ No se pudo guardar el digest del modelo")

    # Análisis rápido
    media_real = 26.5
    aciertos = df[df["media_extraida"] == media_real].shape[0]
    print(f"\n=== ANÁLISIS RÁPIDO ===")
    print(
        f"Tasa de acierto en la media: {aciertos}/{len(df)} = {aciertos / len(df) * 100:.1f}%"
    )
    print("\nResumen por temperatura:")
    print(
        df.groupby("temperatura")[["longitud_palabras", "tiempo_seg"]]
        .agg(["mean", "std"])
        .round(3)
    )


if __name__ == "__main__":
    main()
