#!/usr/bin/env python3
"""Orquestador principal: ejecuta el sistema multi-agente LangGraph sobre el mini-benchmark.
Guarda trazas JSON de cada tarea y un resumen final con tasa de aprobación."""

import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, Any

from sem20304_grafo_multiagente import build_multi_agent_graph


def run_benchmark(
    benchmark_path: str = "benchmark/benchmark.json",
    datasets_dir: str = "datasets",
    output_dir: str = "traces",
    analyst_model: str = "qwen3:8b",
    critic_model: str = "qwen3:8b",
    seed: int = 42,
):
    if not os.path.exists(benchmark_path):
        print(f"❌ Benchmark no encontrado: {benchmark_path}")
        sys.exit(1)

    with open(benchmark_path, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    print(f"Construyendo grafo multi-agente (semilla={seed})...")
    app = build_multi_agent_graph(
        analyst_model=analyst_model,
        critic_model=critic_model,
        seed=seed,
        max_iterations=10,
        max_refinements=3,
    )

    results: Dict[str, Any] = {}
    experiment_id = datetime.now(timezone.utc).strftime("exp_%Y%m%d_%H%M%S")

    for task in benchmark.get("tasks", []):
        task_id = task["id"]
        dataset_path = os.path.join(datasets_dir, os.path.basename(task["dataset"]))
        if not os.path.exists(dataset_path):
            print(f"⚠️ Dataset no encontrado: {dataset_path}, usando ruta original")
            dataset_path = task["dataset"]

        print(f"\n{'=' * 50}\nTarea {task_id}: {task['title']}\n{'=' * 50}")

        initial_state = {
            "messages": [],
            "task_id": task_id,
            "task_description": task["description"],
            "dataset_path": dataset_path,
            "dataset_content": "",
            "analyst_code": "",
            "analyst_result": "",
            "analyst_error": "",
            "critic_feedback": "",
            "critic_approved": False,
            "iteration_count": 0,
            "refinement_count": 0,
            "max_iterations": 10,
            "trace_steps": [],
        }

        start = time.time()
        try:
            final_state = app.invoke(initial_state)
            elapsed = time.time() - start

            final_answer = ""
            for msg in reversed(final_state.get("messages", [])):
                content = msg.content if hasattr(msg, "content") else ""
                if "FINAL ANSWER:" in content:
                    final_answer = content
                    break

            print(
                f"  ✅ Completada en {elapsed:.1f}s | Aprobada: {final_state.get('critic_approved', False)}"
            )
            print(
                f"  Iteraciones: {final_state.get('iteration_count', 0)}, Refinamientos: {final_state.get('refinement_count', 0)}"
            )

        except Exception as e:
            print(f"  ❌ Error: {e}")
            elapsed = time.time() - start
            final_state = {
                "messages": [],
                "critic_approved": False,
                "trace_steps": [],
                "iteration_count": 0,
                "refinement_count": 0,
            }
            final_answer = f"ERROR: {e}"

        trace_data = {
            "experiment_id": f"{experiment_id}_{task_id}",
            "task_id": task_id,
            "task_title": task["title"],
            "task_description": task["description"],
            "ground_truth": task.get("ground_truth", {}),
            "model": {"analyst": analyst_model, "critic": critic_model, "seed": seed},
            "trace": final_state.get("trace_steps", []),
            "approved": final_state.get("critic_approved", False),
            "feedback": final_state.get("critic_feedback", ""),
            "final_answer": final_answer,
            "total_duration_sec": elapsed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        trace_path = os.path.join(output_dir, f"{experiment_id}_{task_id}.json")
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, indent=2, ensure_ascii=False)
        results[task_id] = {
            "task_id": task_id,
            "success": final_state.get("critic_approved", False),
            "trace_file": os.path.basename(trace_path),
            "duration_sec": elapsed,
        }

    summary = {
        "experiment_id": experiment_id,
        "benchmark": benchmark.get("benchmark_name", "unknown"),
        "models": {"analyst": analyst_model, "critic": critic_model},
        "seed": seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_tasks": len(benchmark.get("tasks", [])),
        "approved_tasks": sum(1 for r in results.values() if r["success"]),
        "results": results,
    }
    summary_path = os.path.join(output_dir, f"{experiment_id}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 50}")
    print(
        f"RESUMEN: {summary['approved_tasks']}/{summary['total_tasks']} tareas aprobadas"
    )
    print(f"Traces en: {output_dir}/")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sistema multi-agente LangGraph")
    parser.add_argument("--benchmark", default="benchmark/benchmark.json")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--output", default="traces")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--analyst-model", default="qwen3:8b")
    parser.add_argument("--critic-model", default="qwen3:8b")
    args = parser.parse_args()

    run_benchmark(
        benchmark_path=args.benchmark,
        datasets_dir=args.datasets,
        output_dir=args.output,
        seed=args.seed,
        analyst_model=args.analyst_model,
        critic_model=args.critic_model,
    )
