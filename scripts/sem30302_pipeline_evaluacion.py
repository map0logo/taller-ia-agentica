#!/usr/bin/env python3
"""Pipeline automatizado de evaluación: ejecuta el agente N veces con distintas semillas,
   evalúa cada respuesta con el juez Phi-4 y calcula IC bootstrap + métricas."""

import json
import os
import time
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from collections import Counter

from sem30101_bootstrap_functions import bootstrap_across_seeds
from sem30301_juez_phi4 import numeric_evaluation


class EvaluationPipeline:
    """Pipeline de evaluación con múltiples semillas y Self-Consistency."""

    def __init__(
        self,
        benchmark_path: str = "benchmark/benchmark.json",
        datasets_dir: str = "datasets",
        output_dir: str = "evaluacion",
        n_seeds: int = 30,
        base_seed: int = 42,
        self_consistency_k: int = 1,
        agent_temperature: float = 0.0,
    ):
        self.benchmark_path = benchmark_path
        self.datasets_dir = datasets_dir
        self.output_dir = output_dir
        self.n_seeds = n_seeds
        self.base_seed = base_seed
        self.self_consistency_k = self_consistency_k
        self.agent_temperature = agent_temperature
        os.makedirs(output_dir, exist_ok=True)

        with open(benchmark_path, "r", encoding="utf-8") as f:
            self.benchmark = json.load(f)

    def run_agent_for_task(
        self, task: dict, dataset_path: str, seed: int
    ) -> List[str]:
        """Ejecuta el agente K veces para Self-Consistency. Retorna lista de respuestas."""
        responses = []
        for _ in range(self.self_consistency_k):
            try:
                from sem20304_grafo_multiagente import build_multi_agent_graph
                app = build_multi_agent_graph(
                    analyst_temperature=self.agent_temperature,
                    seed=seed + _,
                    max_iterations=10,
                    max_refinements=3,
                )
                initial_state = {
                    "messages": [],
                    "task_id": task["id"],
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
                final_state = app.invoke(initial_state)
                for msg in reversed(final_state.get("messages", [])):
                    if "FINAL ANSWER:" in str(getattr(msg, "content", "")):
                        responses.append(msg.content)
                        break
                else:
                    responses.append("ERROR: sin FINAL ANSWER")
            except Exception as e:
                responses.append(f"ERROR: {e}")
        return responses

    def run(self) -> Dict[str, Any]:
        """Ejecuta el pipeline completo."""
        experiment_id = datetime.now(timezone.utc).strftime("eval_%Y%m%d_%H%M%S")
        seeds = list(range(self.base_seed, self.base_seed + self.n_seeds))
        all_results = []

        print(f"Pipeline: {self.n_seeds} semillas, Self-Consistency K={self.self_consistency_k}")
        print(f"Temperatura: {self.agent_temperature}\n")

        for idx, seed in enumerate(seeds):
            for task in self.benchmark.get("tasks", []):
                dataset_path = os.path.join(self.datasets_dir, os.path.basename(task["dataset"]))
                if not os.path.exists(dataset_path):
                    dataset_path = task["dataset"]

                responses = self.run_agent_for_task(task, dataset_path, seed)

                # Self-Consistency: voto mayoritario
                if self.self_consistency_k > 1 and responses:
                    final_response = Counter(responses).most_common(1)[0][0]
                elif responses:
                    final_response = responses[0]
                else:
                    final_response = "ERROR: sin respuesta"

                num_eval = numeric_evaluation(
                    final_response,
                    task["ground_truth"].get("values", {}),
                    task["ground_truth"].get("tolerance", 0.05),
                )

                all_results.append({
                    "experiment_id": experiment_id,
                    "seed": seed,
                    "task_id": task["id"],
                    "task_title": task["title"],
                    "difficulty": task["difficulty"],
                    "final_response": final_response[:500],
                    "self_consistency_k": self.self_consistency_k,
                    "correct": num_eval["verdict"] == "CORRECT",
                    "score": num_eval["score"],
                    "evaluation_details": json.dumps(num_eval.get("details", {})),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })

            print(f"  [{idx+1}/{self.n_seeds}] Semilla {seed}: completada")

        df = pd.DataFrame(all_results)
        results_path = os.path.join(self.output_dir, f"{experiment_id}_results.csv")
        df.to_csv(results_path, index=False)

        summary = self._compute_summary(df, experiment_id)
        summary_path = os.path.join(self.output_dir, f"{experiment_id}_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*50}")
        print(f"Tasa de éxito: {summary['overall_success_rate']:.1%}")
        print(f"IC 95%: [{summary['ci_lower']:.1%}, {summary['ci_upper']:.1%}]")
        print(f"Resultados: {results_path}")
        return summary

    def _compute_summary(self, df: pd.DataFrame, experiment_id: str) -> dict:
        per_seed = df.groupby("seed")["correct"].mean().values
        matrix = per_seed.reshape(-1, 1)  # shape para bootstrap_across_seeds
        # Para tareas múltiples necesitamos matriz seeds × tasks
        boot = bootstrap_across_seeds(
            df.pivot_table(index="seed", columns="task_id", values="correct", fill_value=0).values,
            n_bootstrap=2000,
        )
        return {
            "experiment_id": experiment_id,
            "n_seeds": self.n_seeds,
            "n_tasks": len(self.benchmark.get("tasks", [])),
            "self_consistency_k": self.self_consistency_k,
            "overall_success_rate": boot["overall_rate"],
            "ci_lower": boot["ci_lower"],
            "ci_upper": boot["ci_upper"],
            "bootstrap_std": boot["bootstrap_std"],
            "per_seed_rates": boot["per_seed_rates"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Pipeline de evaluación")
    parser.add_argument("--benchmark", default="benchmark/benchmark.json")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--output", default="evaluacion")
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--sc-k", type=int, default=1, help="Self-Consistency K")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    pipeline = EvaluationPipeline(
        benchmark_path=args.benchmark,
        datasets_dir=args.datasets,
        output_dir=args.output,
        n_seeds=args.n_seeds,
        base_seed=args.base_seed,
        self_consistency_k=args.sc_k,
        agent_temperature=args.temperature,
    )
    pipeline.run()
