#!/usr/bin/env python3
"""Agente Crítico/Validador para LangGraph.
Revisa el análisis del Agente Analista y determina si es correcto.
Evalúa corrección matemática, metodología, uso de herramientas y completitud."""

import re
import time
from typing import Dict, Any, List

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama


CRITIC_SYSTEM_PROMPT = """\
Eres un Agente Crítico/Validador de análisis estadísticos. Tu tarea es revisar el trabajo
del Agente Analista y determinar si el análisis es correcto, completo y riguroso.

CRITERIOS DE EVALUACIÓN:
1. Corrección matemática: ¿Los cálculos son correctos?
2. Metodología apropiada: ¿Se usó la prueba estadística adecuada?
3. Uso correcto de herramientas: ¿El código Python es correcto?
4. Completitud: ¿Se respondió lo que pedía la tarea?
5. Formato de salida: ¿La respuesta contiene los valores solicitados?
6. Consistencia: ¿Los resultados son coherentes con los datos?

FORMATO DE RESPUESTA:
APPROVED: [true/false]
FEEDBACK: [si APPROVED=false, explica qué debe corregirse]
SUMMARY: [resumen breve de la evaluación]
"""

CRITIC_TASK_TEMPLATE = """\
TAREA ORIGINAL: {task_description}

RESPUESTA DEL ANALISTA:
{analyst_response}

CÓDIGO EJECUTADO POR EL ANALISTA:
{analyst_code}

RESULTADO DE EJECUCIÓN:
{analyst_result}

Evalúa si la respuesta del analista es correcta.
"""


def create_critic_node(
    model_name: str = "qwen3:8b",
    temperature: float = 0.0,
    seed: int = 42,
):
    """Crea la función NODO del agente crítico para LangGraph."""

    llm = ChatOllama(
        model=model_name, temperature=temperature, seed=seed, top_p=0.95, top_k=40
    )

    def _parse_critic_response(response: str) -> Dict[str, Any]:
        approved_match = re.search(r"APPROVED:\s*(true|false)", response, re.IGNORECASE)
        feedback_match = re.search(
            r"FEEDBACK:\s*(.+?)(?=\n[A-Z]+:|\Z)", response, re.DOTALL
        )
        return {
            "approved": approved_match.group(1).lower() == "true"
            if approved_match
            else False,
            "feedback": feedback_match.group(1).strip() if feedback_match else "",
            "raw_response": response,
        }

    def critic_node(state: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.time()
        trace_steps: List[Dict[str, Any]] = list(state.get("trace_steps", []))

        # Buscar respuesta del analista en los mensajes
        analyst_response = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, AIMessage):
                analyst_response = msg.content
                break

        critic_prompt = CRITIC_TASK_TEMPLATE.format(
            task_description=state.get("task_description", ""),
            analyst_response=analyst_response,
            analyst_code=state.get("analyst_code", "(sin código)"),
            analyst_result=state.get("analyst_result", "(sin resultado)"),
        )

        response = llm.invoke(
            [
                SystemMessage(content=CRITIC_SYSTEM_PROMPT),
                HumanMessage(content=critic_prompt),
            ]
        )
        parsed = _parse_critic_response(response.content)

        trace_steps.append(
            {
                "step": len(trace_steps) + 1,
                "node": "critic",
                "approved": parsed["approved"],
                "feedback": parsed["feedback"],
                "duration_ms": (time.time() - start_time) * 1000,
            }
        )

        return {
            "critic_feedback": parsed["feedback"],
            "critic_approved": parsed["approved"],
            "messages": [AIMessage(content=response.content)],
            "iteration_count": state.get("iteration_count", 0) + 1,
            "refinement_count": state.get("refinement_count", 0)
            + (0 if parsed["approved"] else 1),
            "trace_steps": trace_steps,
        }

    return critic_node


if __name__ == "__main__":
    print("Agente Crítico definido. Usa create_critic_node() para instanciarlo.")
    print(f"Modelo por defecto: qwen3:8b")
