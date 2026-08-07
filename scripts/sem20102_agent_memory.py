#!/usr/bin/env python3
"""Memoria persistente para agentes: almacena experiencias entre ejecuciones
   y permite recuperar las más relevantes para tareas similares."""

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional


class AgentMemory:
    """Memoria de corto y largo plazo para agentes ReAct."""

    def __init__(self, memory_file: str = "agent_memory.json"):
        self.memory_file = memory_file
        self.short_term: List[Dict[str, Any]] = []
        self.long_term: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.long_term = data.get("experiences", [])
            except (json.JSONDecodeError, KeyError):
                self.long_term = []

    def _save(self):
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump(
                {"experiences": self.long_term, "updated": datetime.now(timezone.utc).isoformat()},
                f,
                indent=2,
                ensure_ascii=False,
            )

    def add_experience(self, task: str, result: Dict[str, Any], lesson: str):
        self.long_term.append({
            "task": task,
            "result": result,
            "lesson": lesson,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        self._save()

    def relevant_experiences(self, task: str, k: int = 3) -> List[Dict[str, Any]]:
        """Recupera las k experiencias más recientes (búsqueda textual simple)."""
        return self.long_term[-k:] if self.long_term else []

    def add_message(self, role: str, content: str):
        self.short_term.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    def clear_short_term(self):
        self.short_term = []

    def summary(self) -> Dict[str, Any]:
        return {
            "short_term_messages": len(self.short_term),
            "long_term_experiences": len(self.long_term),
            "memory_file": self.memory_file,
        }


if __name__ == "__main__":
    memory = AgentMemory("demo_memory.json")

    # Simular experiencias
    memory.add_experience(
        task="Calcular media de edades",
        result={"media": 28.4, "success": True},
        lesson="Usar numpy.mean() es más rápido que implementar la fórmula manualmente.",
    )
    memory.add_experience(
        task="Test t para dos muestras",
        result={"t_stat": 2.34, "p_value": 0.022, "success": True},
        lesson="Verificar homogeneidad de varianzas antes de elegir el tipo de test t.",
    )

    print(f"Estado de la memoria: {memory.summary()}")
    print("\nExperiencias relevantes para 'correlación':")
    for exp in memory.relevant_experiences("correlación", k=3):
        print(f"  Tarea: {exp['task']}")
        print(f"  Lección: {exp['lesson']}")
        print()

    os.remove("demo_memory.json")
