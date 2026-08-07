#!/usr/bin/env python3
"""Agente Analista de Datos para LangGraph.
Razona sobre datasets, genera código Python y ejecuta herramientas (CSV reader, Python REPL).
Usa Ollama con Qwen3 como motor de razonamiento."""

import json
import re
import time
import sys
from typing import Dict, Any, List, Optional

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_ollama import ChatOllama

# ── Prompt del sistema ────────────────────────────────────────────
ANALYST_SYSTEM_PROMPT = """\
Eres un Agente Analista de Datos especializado en estadística con Python.
Tienes acceso a las siguientes herramientas:

1. csv_reader(ruta): Lee un CSV y devuelve columnas, tipos y vista previa.
2. python_repl(codigo): Ejecuta código Python (pandas, numpy, scipy, matplotlib).
3. save_plot(nombre_archivo): Guarda la figura actual de matplotlib.

INSTRUCCIONES:
- Piensa paso a paso antes de actuar.
- Cuando uses python_repl, escribe código claro y bien comentado.
- Siempre imprime los resultados con print() para verlos.
- Si necesitas calcular estadísticas, usa scipy.stats.
- Para cada acción, debes generar EXACTAMENTE una llamada a herramienta.

FORMATO DE RESPUESTA:
Thought: [tu razonamiento paso a paso]
Action: [nombre de la herramienta]
Action Input: [argumentos en formato JSON o string]
"""

ANALYST_TASK_TEMPLATE = """\
TAREA #{task_id}: {task_description}

Dataset disponible en: {dataset_path}

Contenido del dataset:
{dataset_content}

INSTRUCCIONES ADICIONALES:
- Primero lee el CSV con csv_reader para entender los datos.
- Luego escribe y ejecuta el código Python necesario.
- Al finalizar, responde con: FINAL ANSWER: [tu respuesta completa]
"""


def create_analyst_node(
    csv_reader_callable,
    python_repl_callable,
    plot_saver_callable,
    model_name: str = "qwen3:8b",
    temperature: float = 0.0,
    seed: int = 42,
):
    """Crea la función NODO del agente analista para LangGraph."""

    llm = ChatOllama(
        model=model_name, temperature=temperature, seed=seed, top_p=0.95, top_k=40
    )

    def _parse_tool_call(response: str) -> Dict[str, Optional[str]]:
        thought = re.search(r"Thought:\s*(.+?)(?=\nAction:|\Z)", response, re.DOTALL)
        action = re.search(r"Action:\s*(\w+)", response)
        action_input = re.search(
            r"Action Input:\s*(.+?)(?=\n\n|\nThought:|\nAction:|\Z)",
            response,
            re.DOTALL,
        )
        return {
            "thought": thought.group(1).strip() if thought else None,
            "action": action.group(1).strip() if action else None,
            "action_input": action_input.group(1).strip() if action_input else None,
        }

    def _execute_tool(action: str, action_input: str) -> str:
        if action == "csv_reader":
            result = csv_reader_callable(action_input.strip().strip("'\""))
        elif action == "python_repl":
            result = python_repl_callable(action_input.strip())
        elif action == "save_plot":
            result = plot_saver_callable(action_input.strip())
        else:
            return f"Herramienta desconocida: {action}."
        return json.dumps(result, indent=2, ensure_ascii=False)

    def _is_final_answer(response: str) -> bool:
        return "FINAL ANSWER:" in response

    def analyst_node(state: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.time()
        iteration = state.get("iteration_count", 0)
        max_iter = state.get("max_iterations", 10)
        trace_steps: List[Dict[str, Any]] = list(state.get("trace_steps", []))

        if iteration >= max_iter:
            return {
                "messages": [
                    AIMessage(content="FINAL ANSWER: Límite de iteraciones alcanzado.")
                ],
                "iteration_count": iteration,
                "trace_steps": trace_steps,
            }

        messages = [
            SystemMessage(content=ANALYST_SYSTEM_PROMPT),
            HumanMessage(
                content=ANALYST_TASK_TEMPLATE.format(
                    task_id=state.get("task_id", ""),
                    task_description=state.get("task_description", ""),
                    dataset_path=state.get("dataset_path", "N/A"),
                    dataset_content=state.get("dataset_content", "(no leído aún)"),
                )
            ),
        ]

        feedback = state.get("critic_feedback")
        if feedback and not state.get("critic_approved", True):
            messages.append(
                HumanMessage(
                    content=f"FEEDBACK DEL REVISOR:\n{feedback}\n\nCorrige tu análisis y responde de nuevo."
                )
            )

        response = llm.invoke(messages)
        response_text = response.content

        if _is_final_answer(response_text):
            trace_steps.append(
                {
                    "step": len(trace_steps) + 1,
                    "node": "analyst_final",
                    "output": response_text,
                    "duration_ms": (time.time() - start_time) * 1000,
                }
            )
            return {
                "messages": [AIMessage(content=response_text)],
                "iteration_count": iteration + 1,
                "trace_steps": trace_steps,
            }

        parsed = _parse_tool_call(response_text)
        trace_steps.append(
            {
                "step": len(trace_steps) + 1,
                "node": "analyst_think",
                "thought": parsed["thought"],
                "action": parsed.get("action"),
                "action_input": parsed.get("action_input"),
                "duration_ms": (time.time() - start_time) * 1000,
            }
        )

        tool_updates: Dict[str, Any] = {}
        if parsed["action"]:
            tool_start = time.time()
            tool_result = _execute_tool(
                parsed["action"], parsed.get("action_input", "")
            )
            trace_steps.append(
                {
                    "step": len(trace_steps) + 1,
                    "node": "analyst_tool",
                    "tool": parsed["action"],
                    "result": tool_result[:500],
                    "success": "ERROR" not in tool_result[:50],
                    "duration_ms": (time.time() - tool_start) * 1000,
                }
            )
            tool_updates["messages"] = [
                AIMessage(content=response_text),
                ToolMessage(content=tool_result, tool_call_id=f"tool_{iteration}"),
            ]
            if parsed["action"] == "python_repl":
                tool_updates["analyst_code"] = parsed.get("action_input", "")
            tool_updates["analyst_result"] = tool_result

        tool_updates["iteration_count"] = iteration + 1
        tool_updates["trace_steps"] = trace_steps
        if "messages" not in tool_updates:
            tool_updates["messages"] = [AIMessage(content=response_text)]
        return tool_updates

    return analyst_node


if __name__ == "__main__":
    print(
        "Agente Analista definido. Usa create_analyst_node() con herramientas reales para instanciarlo."
    )
    print(f"Modelo por defecto: qwen3:8b")
