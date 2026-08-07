#!/usr/bin/env python3
"""Cliente ligero para interactuar con Ollama vía API REST.
Compatible con cualquier modelo servido localmente (Qwen3, Phi-4, etc.)."""

import requests
import json
import time
from typing import Dict, Any, Optional


class OllamaClient:
    """Cliente para Ollama vía API REST en http://localhost:11434."""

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
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Envía un prompt y devuelve la respuesta con metadatos de inferencia."""
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "top_p": top_p,
                "top_k": top_k,
                "num_predict": max_tokens,
            },
        }

        start_time = time.time()
        response = self.session.post(
            f"{self.base_url}/api/generate", data=json.dumps(payload)
        )
        elapsed = time.time() - start_time

        if response.status_code != 200:
            raise RuntimeError(
                f"Error en Ollama ({response.status_code}): {response.text}"
            )

        result = response.json()
        result["_request_time_sec"] = elapsed
        return result

    def list_models(self) -> list:
        """Lista los modelos disponibles en Ollama."""
        resp = self.session.get(f"{self.base_url}/api/tags")
        resp.raise_for_status()
        return resp.json().get("models", [])

    def model_info(self, model: str) -> Dict[str, Any]:
        """Obtiene información detallada de un modelo."""
        resp = self.session.post(
            f"{self.base_url}/api/show", data=json.dumps({"model": model})
        )
        resp.raise_for_status()
        return resp.json()


if __name__ == "__main__":
    cliente = OllamaClient()

    # Verificar conexión y modelos disponibles
    print("=== Verificando Ollama ===\n")
    try:
        models = cliente.list_models()
        print(f"Modelos disponibles: {len(models)}")
        for m in models:
            print(f"  - {m.get('name', '?')} ({m.get('size', '?')} bytes)")
        print()

        # Prueba rápida
        print("=== Prueba de generación ===\n")
        respuesta = cliente.generate(
            prompt="Responde solo con 'Conexión exitosa'.",
            temperature=0.0,
            max_tokens=20,
        )
        print(f"Respuesta: {respuesta['response'].strip()}")
        print(f"Tiempo: {respuesta['_request_time_sec']:.2f}s")
        print(f"Tokens generados: {respuesta.get('eval_count', 'N/A')}")

    except requests.ConnectionError:
        print(
            "❌ No se pudo conectar con Ollama. Asegúrate de que 'ollama serve' está corriendo."
        )
    except Exception as e:
        print(f"❌ Error: {e}")
