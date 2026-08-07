#!/usr/bin/env python3
"""Modelo Juez con Phi-4 para evaluar respuestas de agentes sin sesgo de autoevaluación.
   Phi-4 es de una familia de modelos distinta a Qwen3, lo que reduce el sesgo.
   Incluye fallback determinista con evaluación numérica exacta."""

import json
import re
import sys
from typing import Dict, Any, Optional

JUDGE_SYSTEM_PROMPT = """\
Eres un evaluador experto de análisis estadísticos. Tu tarea es juzgar si la respuesta
de un agente de IA es correcta comparándola con el ground truth proporcionado.

CRITERIOS DE EVALUACIÓN:
1. EXACTITUD NUMÉRICA: El valor reportado debe estar dentro de la tolerancia especificada.
2. COMPLETITUD: La respuesta debe incluir todos los valores solicitados en la tarea.
3. FORMATO: La respuesta debe ser clara y contener los resultados en formato legible.

FORMATO DE RESPUESTA (OBLIGATORIO):
{
  "verdict": "CORRECT" | "INCORRECT" | "PARTIALLY_CORRECT",
  "score": <float entre 0.0 y 1.0>,
  "reasoning": "<explicación breve en español>",
  "errors": ["<error 1>", "<error 2>"]
}
"""


class Phi4Judge:
    """Evaluador usando Phi-4 como juez independiente."""

    def __init__(self, model: str = "phi4:14b", temperature: float = 0.0, seed: int = 99):
        self.model = model
        self.temperature = temperature
        self.seed = seed

    def evaluate(
        self,
        task_description: str,
        agent_response: str,
        ground_truth: dict,
        tolerance: float = 0.05,
    ) -> Dict[str, Any]:
        """Evalúa la respuesta del agente con Phi-4."""
        try:
            from langchain_ollama import ChatOllama
            from langchain_core.messages import SystemMessage, HumanMessage

            llm = ChatOllama(model=self.model, temperature=self.temperature, seed=self.seed, top_p=0.95, top_k=40)

            user_prompt = f"""\
TAREA: {task_description}

RESPUESTA DEL AGENTE:
{agent_response}

GROUND TRUTH:
{json.dumps(ground_truth, indent=2, ensure_ascii=False)}

TOLERANCIA NUMÉRICA: ±{tolerance}

Responde EXACTAMENTE en el formato JSON especificado.
"""
            response = llm.invoke([
                SystemMessage(content=JUDGE_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ])

            json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
            if json_match:
                evaluation = json.loads(json_match.group(0))
            else:
                evaluation = {"verdict": "ERROR", "score": 0.0, "reasoning": "No JSON", "errors": ["Parse error"]}

        except (ImportError, Exception) as e:
            evaluation = {"verdict": "ERROR", "score": 0.0, "reasoning": str(e)[:200], "errors": ["Judge unavailable"]}

        evaluation.setdefault("verdict", "UNKNOWN")
        evaluation.setdefault("score", 0.0)
        evaluation.setdefault("reasoning", "")
        evaluation.setdefault("errors", [])
        return evaluation


def numeric_evaluation(
    agent_response: str,
    ground_truth: dict,
    tolerance: float = 0.05,
) -> Dict[str, Any]:
    """Evaluación determinista por extracción de números (fallback sin LLM)."""
    results = {}
    all_correct = True

    for key, expected in ground_truth.items():
        patterns = [
            rf'{key}\s*[=:≈]\s*([-\d.]+)',
            rf'{key}:\s*([-\d.]+)',
        ]
        found = None
        for pat in patterns:
            match = re.search(pat, agent_response, re.IGNORECASE)
            if match:
                try:
                    found = float(match.group(1))
                except ValueError:
                    pass
                break

        if found is not None and isinstance(expected, (int, float)):
            error = abs(found - expected)
            correct = error <= tolerance
            results[key] = {"expected": expected, "extracted": found, "error": error, "correct": correct}
            if not correct:
                all_correct = False
        else:
            results[key] = {"expected": expected, "extracted": found, "error": None, "correct": False}
            all_correct = False

    return {
        "verdict": "CORRECT" if all_correct else "INCORRECT",
        "score": sum(1 for r in results.values() if r["correct"]) / max(len(results), 1),
        "details": results,
    }


if __name__ == "__main__":
    # Demo: evaluación numérica sin LLM
    response = "Media: 28.4, Mediana: 27.0, Desviación estándar: 8.2"
    truth = {"media": 28.4, "mediana": 27.0, "std": 8.2}
    result = numeric_evaluation(response, truth, tolerance=0.1)
    print("=== Evaluación Numérica (sin LLM) ===\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
