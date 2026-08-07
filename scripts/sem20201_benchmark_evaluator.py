#!/usr/bin/env python3
"""Evaluador automatizado de respuestas de agentes contra un benchmark JSON.
Compara valores extraídos de la respuesta del agente con ground truth."""

import json
import re
import os
import sys
from typing import Any, Dict, Optional


class BenchmarkEvaluator:
    """Evalúa respuestas de agentes contra un benchmark con ground truth determinista."""

    def __init__(self, benchmark_path: str):
        if not os.path.exists(benchmark_path):
            raise FileNotFoundError(f"Benchmark no encontrado: {benchmark_path}")
        with open(benchmark_path, "r", encoding="utf-8") as f:
            self.benchmark = json.load(f)
        self.tasks = {task["id"]: task for task in self.benchmark["tasks"]}

    def evaluate_task(self, task_id: str, agent_response: str) -> Dict[str, Any]:
        task = self.tasks[task_id]
        gt = task["ground_truth"]
        tolerance = gt.get("tolerance", 0.0)

        extracted = self._extract_values(agent_response, task)
        comparison = self._compare(
            extracted,
            gt["values"],
            tolerance,
            task["evaluation"].get("field_mappings", {}),
        )

        return {
            "task_id": task_id,
            "title": task["title"],
            "difficulty": task["difficulty"],
            "success": comparison["all_match"],
            "extracted": extracted,
            "expected": gt["values"],
            "details": comparison["details"],
            "agent_response_snippet": agent_response[:300],
        }

    def _extract_values(self, response: str, task: Dict[str, Any]) -> Dict[str, Any]:
        mappings = task["evaluation"].get("field_mappings", {})
        extracted: Dict[str, Any] = {}

        for gt_key, agent_key in mappings.items():
            patterns = [
                rf"{agent_key}\s*[=:≈]\s*([\d.]+)",
                rf"{agent_key}\s*=\s*([\d.]+)",
                rf"{agent_key}:\s*([\d.]+)",
                rf"{agent_key}\s+(\d+\.?\d*)",
                rf"{agent_key}.*?([\d.]+)",
            ]
            for pattern in patterns:
                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    try:
                        extracted[gt_key] = float(match.group(1))
                    except ValueError:
                        extracted[gt_key] = match.group(1).strip()
                    break

        return extracted

    def _compare(
        self,
        extracted: Dict[str, Any],
        expected: Dict[str, Any],
        tolerance: float,
        mappings: Dict[str, str],
    ) -> Dict[str, Any]:
        details = {}
        all_match = True

        for key, expected_val in expected.items():
            extracted_val = extracted.get(key)
            if extracted_val is None:
                details[key] = {"match": False, "reason": "missing"}
                all_match = False
            elif isinstance(expected_val, (int, float)) and isinstance(
                extracted_val, (int, float)
            ):
                diff = abs(extracted_val - expected_val)
                match = diff <= tolerance
                details[key] = {
                    "match": match,
                    "expected": expected_val,
                    "extracted": extracted_val,
                    "difference": diff,
                    "tolerance": tolerance,
                }
                if not match:
                    all_match = False
            else:
                match = (
                    str(extracted_val).strip().lower()
                    == str(expected_val).strip().lower()
                )
                details[key] = {
                    "match": match,
                    "expected": expected_val,
                    "extracted": extracted_val,
                }
                if not match:
                    all_match = False

        return {"all_match": all_match, "details": details}

    def evaluate_all(self, results: Dict[str, str]) -> Dict[str, Any]:
        evaluations = [self.evaluate_task(tid, resp) for tid, resp in results.items()]
        success_count = sum(1 for e in evaluations if e["success"])
        total = len(evaluations)

        return {
            "benchmark": self.benchmark["benchmark_name"],
            "total_tasks": total,
            "success_count": success_count,
            "success_rate": success_count / total if total > 0 else 0.0,
            "per_task": evaluations,
        }


if __name__ == "__main__":
    # Demo: crear benchmark temporal y evaluar
    demo_benchmark = {
        "benchmark_name": "Demo Benchmark",
        "version": "1.0.0",
        "tasks": [
            {
                "id": "task_001",
                "title": "Media y mediana",
                "description": "Calcula media y mediana.",
                "dataset": "demo.csv",
                "ground_truth": {
                    "type": "numeric_set",
                    "values": {"media": 28.4, "mediana": 27.0},
                    "tolerance": 0.1,
                },
                "difficulty": "easy",
                "tools_required": ["python_repl"],
                "evaluation": {
                    "method": "compare_numeric_dict",
                    "field_mappings": {"media": "media", "mediana": "mediana"},
                },
            }
        ],
    }

    demo_path = "/tmp/demo_benchmark.json"
    with open(demo_path, "w") as f:
        json.dump(demo_benchmark, f)

    evaluator = BenchmarkEvaluator(demo_path)
    response = "Media: 28.4, Mediana: 27.0"

    result = evaluator.evaluate_task("task_001", response)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    os.remove(demo_path)
