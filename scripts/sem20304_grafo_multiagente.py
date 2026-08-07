#!/usr/bin/env python3
"""Construcción del grafo de estado multi-agente con LangGraph: Analista + Crítico.
Flujo: Analista razona y ejecuta herramientas → Crítico evalúa → aprueba o refina."""

from typing import TypedDict, List, Dict, Any, Optional, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

from sem20301_herramientas import CSVReader, PythonREPL, PlotSaver
from sem20302_agente_analista import create_analyst_node
from sem20303_agente_critico import create_critic_node


# ── Estado compartido ─────────────────────────────────────────────
class MultiAgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    task_id: str
    task_description: str
    dataset_path: str
    dataset_content: Optional[str]
    analyst_code: Optional[str]
    analyst_result: Optional[str]
    analyst_error: Optional[str]
    critic_feedback: Optional[str]
    critic_approved: bool
    iteration_count: int
    refinement_count: int
    max_iterations: int
    trace_steps: List[Dict[str, Any]]


def build_multi_agent_graph(
    analyst_model: str = "qwen3:8b",
    critic_model: str = "qwen3:8b",
    analyst_temperature: float = 0.0,
    critic_temperature: float = 0.0,
    seed: int = 42,
    max_iterations: int = 10,
    max_refinements: int = 3,
):
    """Construye el grafo Analista + Crítico con LangGraph."""

    # Herramientas compartidas
    csv_reader = CSVReader()
    python_repl = PythonREPL()
    plot_saver = PlotSaver()

    def _csv_reader_fn(path: str) -> Dict[str, Any]:
        return csv_reader.read_csv(path)

    def _python_repl_fn(code: str) -> Dict[str, Any]:
        return python_repl.execute(code)

    def _plot_saver_fn(filename: str) -> Dict[str, Any]:
        return plot_saver.save_figure(filename)

    # Nodos
    analyst_node_fn = create_analyst_node(
        _csv_reader_fn,
        _python_repl_fn,
        _plot_saver_fn,
        model_name=analyst_model,
        temperature=analyst_temperature,
        seed=seed,
    )
    critic_node_fn = create_critic_node(
        model_name=critic_model,
        temperature=critic_temperature,
        seed=seed,
    )

    workflow = StateGraph(MultiAgentState)
    workflow.add_node("analyst", analyst_node_fn)
    workflow.add_node("critic", critic_node_fn)
    workflow.set_entry_point("analyst")

    def _should_continue(state: MultiAgentState) -> str:
        messages = state.get("messages", [])
        if not messages:
            return "analyst"
        content = messages[-1].content if hasattr(messages[-1], "content") else ""
        if "FINAL ANSWER:" in content:
            return "critic"
        if state.get("iteration_count", 0) >= state.get("max_iterations", 10):
            return "critic"
        return "analyst"

    def _should_accept(state: MultiAgentState) -> str:
        if state.get("critic_approved", False):
            return "end"
        if state.get("refinement_count", 0) >= max_refinements:
            return "end"
        return "analyst"

    workflow.add_conditional_edges(
        "analyst",
        _should_continue,
        {
            "analyst": "analyst",
            "critic": "critic",
        },
    )
    workflow.add_conditional_edges(
        "critic",
        _should_accept,
        {
            "analyst": "analyst",
            "end": END,
        },
    )

    return workflow.compile()


if __name__ == "__main__":
    print("Grafo multi-agente definido. Usa build_multi_agent_graph() para compilarlo.")
    print("Topología: ANALYST ⇄ CRITIC → END")
    print("Herramientas: CSVReader, PythonREPL, PlotSaver")
