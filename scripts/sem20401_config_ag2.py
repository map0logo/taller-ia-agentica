#!/usr/bin/env python3
"""Configuración de AG2 con Ollama para el laboratorio de la Semana 2, Hora 4.
   Define las configuraciones de LLM para Analista y Crítico usando modelos locales."""

import os

def get_llm_config(model: str = "qwen3:8b", temperature: float = 0.0, seed: int = 42, max_tokens: int = 1024) -> dict:
    """Devuelve configuración LLM compatible con Ollama vía API OpenAI."""
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    return {
        "config_list": [{
            "model": model,
            "base_url": base_url,
            "api_key": "ollama",
            "temperature": temperature,
            "seed": seed,
            "top_p": 0.95,
            "max_tokens": max_tokens,
        }],
        "timeout": 120,
    }


# Configuraciones predefinidas para el laboratorio
LLM_CONFIG_ANALYST = get_llm_config(model="qwen3:8b", temperature=0.0, seed=42, max_tokens=1024)
LLM_CONFIG_CRITIC   = get_llm_config(model="qwen3:8b", temperature=0.0, seed=43, max_tokens=512)


if __name__ == "__main__":
    import json
    print("=== Configuración AG2 con Ollama ===\n")
    for name, cfg in [("Analista", LLM_CONFIG_ANALYST), ("Crítico", LLM_CONFIG_CRITIC)]:
        print(f"{name}:")
        cl = cfg["config_list"][0]
        print(f"  Modelo: {cl['model']}")
        print(f"  Base URL: {cl['base_url']}")
        print(f"  Temperatura: {cl['temperature']}, Semilla: {cl['seed']}")
        print()
    print("Asegúrate de que 'ollama serve' está corriendo y los modelos descargados:")
    print("  ollama pull qwen3:8b")
