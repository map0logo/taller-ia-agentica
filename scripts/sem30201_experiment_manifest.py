#!/usr/bin/env python3
"""Manifiesto de reproducibilidad del experimento.
   Genera un 'acta de nacimiento' con digest del modelo, entorno, hardware y parámetros,
   cumpliendo los principios FAIR de ciencia abierta."""

import json
import sys
import subprocess
import platform
from datetime import datetime, timezone
from typing import Dict, Any


def get_ollama_info() -> Dict[str, Any]:
    """Obtiene información de Ollama: versión y modelos disponibles con su digest."""
    info = {"ollama_version": "desconocida", "models": []}
    try:
        result = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=10)
        info["ollama_version"] = result.stdout.strip()
    except Exception:
        pass
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
        for line in result.stdout.strip().split("\n")[1:]:
            parts = line.split()
            if len(parts) >= 3:
                info["models"].append({"name": parts[0], "digest": parts[1], "size": parts[2]})
    except Exception:
        pass
    return info


def get_python_info() -> Dict[str, Any]:
    """Obtiene versión de Python y librerías clave."""
    info = {"python_version": sys.version.split()[0]}
    for lib in ["langgraph", "langchain-core", "langchain-ollama", "numpy", "scipy", "pandas", "matplotlib", "gradio"]:
        try:
            mod = __import__(lib.replace("-", "_"))
            info[lib] = getattr(mod, "__version__", "instalado")
        except ImportError:
            info[lib] = "no instalado"
    return info


def generate_manifest(
    experiment_id: str,
    model_name: str = "qwen3:8b",
    temperature: float = 0.0,
    seed: int = 42,
    top_p: float = 0.95,
) -> Dict[str, Any]:
    """Genera el manifiesto completo de reproducibilidad."""
    return {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": model_name,
            "digest": "sha256:verificar_con_ollama_list",
        },
        "environment": {
            "ollama": get_ollama_info(),
            "python": get_python_info(),
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "processor": platform.processor(),
            },
        },
        "parameters": {
            "temperature": temperature,
            "seed": seed,
            "top_p": top_p,
            "top_k": 40,
        },
        "licensing": {
            "code_license": "Apache-2.0",
            "model_license": "Apache-2.0",
            "benchmark_license": "Apache-2.0",
        },
    }


if __name__ == "__main__":
    experiment_id = datetime.now(timezone.utc).strftime("exp_%Y%m%d_%H%M%S")
    manifest = generate_manifest(experiment_id)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

    output_path = f"manifests/{experiment_id}_manifest.json"
    import os
    os.makedirs("manifests", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nManifiesto guardado en: {output_path}")
