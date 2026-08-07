#!/usr/bin/env python3
"""Registrador de trazabilidad JSON para bucles ReAct multi-agente.
   Cada paso del agente queda registrado con timestamp, entrada, salida y metadatos."""

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class TraceLogger:
    """Registra cada paso del bucle ReAct en un archivo JSON estructurado."""

    def __init__(self, experiment_id: str, output_dir: str = "traces"):
        self.experiment_id = experiment_id
        self.output_dir = output_dir
        self.trace: List[Dict[str, Any]] = []
        self.step_counter = 0
        os.makedirs(output_dir, exist_ok=True)

    def log_step(
        self,
        node: str,
        input_state: Optional[Dict[str, Any]] = None,
        output: Optional[Dict[str, Any]] = None,
        model_output_raw: Optional[str] = None,
        success: bool = True,
        error: Optional[str] = None,
        duration_ms: float = 0.0,
        **kwargs,
    ):
        self.step_counter += 1
        entry: Dict[str, Any] = {
            "step": self.step_counter,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "node": node,
            "input_state": input_state,
            "output": output,
            "model_output_raw": model_output_raw,
            "success": success,
            "error": error,
            "duration_ms": duration_ms,
        }
        entry.update(kwargs)
        self.trace.append(entry)

    def save(self, metadata: Optional[Dict[str, Any]] = None) -> str:
        experiment = {
            "experiment_id": self.experiment_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
            "trace": self.trace,
            "summary": {
                "total_steps": len(self.trace),
                "errors": [t for t in self.trace if not t.get("success")],
            },
        }
        filename = f"{self.output_dir}/{self.experiment_id}.json"
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(experiment, f, indent=2, ensure_ascii=False)
        return filename


if __name__ == "__main__":
    # Demostración
    logger = TraceLogger("demo_trace")
    logger.log_step(
        node="agent_think",
        output={"thought": "Voy a calcular la media.", "action": "python_repl"},
        duration_ms=1234,
    )
    logger.log_step(
        node="tool_execute",
        output={"stdout": "26.5\n"},
        duration_ms=45,
    )
    logger.log_step(
        node="agent_finish",
        output={"final_answer": "La media es 26.5"},
        duration_ms=876,
    )

    path = logger.save(metadata={"model": "qwen3:8b", "temperature": 0.0, "seed": 42})
    print(f"Traza guardada en: {path}")

    # Leer y mostrar
    with open(path) as f:
        data = json.load(f)
    print(f"Total de pasos registrados: {data['summary']['total_steps']}")
    for step in data["trace"]:
        print(f"  Paso {step['step']}: {step['node']} ({step['duration_ms']:.0f}ms)")
