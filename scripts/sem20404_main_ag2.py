#!/usr/bin/env python3
"""Ejecuta el benchmark con AG2: diálogo Analista ↔ Crítico en GroupChat.
   Compara con el esquema LangGraph y guarda trazas completas."""

import json
import os
import sys
from datetime import datetime, timezone

from sem20401_config_ag2 import get_llm_config
from sem20403_experimento_ag2 import AG2Experiment


def run_benchmark_ag2(
    benchmark_path: str = "benchmark/benchmark.json",
    datasets_dir: str = "datasets",
    output_dir: str = "traces_ag2",
    model: str = "qwen3:8b",
    max_rounds: int = 10,
):
    if not os.path.exists(benchmark_path):
        print(f"❌ Benchmark no encontrado: {benchmark_path}")
        sys.exit(1)

    with open(benchmark_path, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    config = get_llm_config(model=model, temperature=0.0, seed=42)
    experiment = AG2Experiment(config, config, max_rounds=max_rounds)
    experiment_id = datetime.now(timezone.utc).strftime("ag2_%Y%m%d_%H%M%S")
    results = {}

    for task in benchmark.get("tasks", []):
        task_id = task["id"]
        dataset_path = os.path.join(datasets_dir, os.path.basename(task["dataset"]))
        if not os.path.exists(dataset_path):
            dataset_path = task["dataset"]

        print(f"\n{'='*50}\nAG2 - Tarea {task_id}: {task['title']}\n{'='*50}")

        result = experiment.run_task(
            task_id=task_id,
            task_description=task["description"],
            dataset_path=dataset_path,
        )

        trace_file = f"{experiment_id}_{task_id}.json"
        trace_path = os.path.join(output_dir, trace_file)
        trace_data = {
            "experiment_id": experiment_id,
            "task_id": task_id,
            "task_title": task["title"],
            "framework": "AG2",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ground_truth": task.get("ground_truth", {}),
            **result,
        }
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, indent=2, ensure_ascii=False)

        results[task_id] = {
            "task_id": task_id,
            "success": result["success"],
            "rounds": result["rounds"],
            "duration_sec": result["duration_sec"],
            "trace_file": trace_file,
        }
        status = "APROBADO" if result["success"] else "RECHAZADO"
        print(f"  {status} en {result['rounds']} turnos ({result['duration_sec']:.1f}s)")

    summary = {
        "experiment_id": experiment_id,
        "framework": "AG2",
        "total_tasks": len(benchmark.get("tasks", [])),
        "approved": sum(1 for r in results.values() if r["success"]),
        "results": results,
    }
    summary_path = os.path.join(output_dir, f"{experiment_id}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"AG2 - Tasa de aprobación: {summary['approved']}/{summary['total_tasks']}")
    print(f"Traces en: {output_dir}/")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark con AG2")
    parser.add_argument("--benchmark", default="benchmark/benchmark.json")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--output", default="traces_ag2")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--max-rounds", type=int, default=10)
    args = parser.parse_args()
    run_benchmark_ag2(args.benchmark, args.datasets, args.output, args.model, args.max_rounds)
