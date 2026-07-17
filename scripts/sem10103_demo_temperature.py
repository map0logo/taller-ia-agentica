import json
import subprocess
import time


def query_ollama(prompt: str, temperature: float = 0.0, seed: int = 42) -> str:
    """Consulta local a Ollama."""
    # Usamos el formato de API compatible con OpenAI
    # (Ollama sirve en http://localhost:11434)
    import requests

    payload = {
        "model": "qwen3:8b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "top_p": 0.95,
            "top_k": 40,
        },
    }

    response = requests.post("http://localhost:11434/api/generate", json=payload)
    return response.json()["response"]


# Demostración en vivo
prompt = """
Eres un asistente estadístico. Dado el siguiente dataset de edades,
calcula la media, mediana y moda.

Datos: [23, 25, 28, 30, 22, 25, 27, 29, 31, 25, 24, 26, 28, 27, 30, 25]
"""

configs = [
    (0.0, 42),
    (0.0, 43),
    (0.7, 42),
    (0.7, 43),
    (1.2, 42),
    (1.5, 42),
]

for T, seed in configs:
    print(f"\n--- T={T}, seed={seed} ---")
    start = time.time()
    response = query_ollama(prompt, temperature=T, seed=seed)
    elapsed = time.time() - start
    print(f"Respuesta:\n{response}...")
    print(f"Tiempo: {elapsed:.2f}s")
