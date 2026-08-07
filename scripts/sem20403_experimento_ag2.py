#!/usr/bin/env python3
"""Orquestador de experimentos AG2: ejecuta el diálogo Analista ↔ Crítico para cada tarea.
   Registra la conversación completa, determina consenso y guarda trazas."""

import json
import time
import os
import sys
from datetime import datetime, timezone
from typing import Dict, Any, Optional

from sem20401_config_ag2 import get_llm_config
from sem20402_agentes_ag2 import create_analyst, create_critic, create_user_proxy


class AG2Experiment:
    """Orquestador del diálogo multi-agente con AG2 GroupChat."""

    def __init__(
        self,
        analyst_config: Dict[str, Any],
        critic_config: Dict[str, Any],
        proxy_config: Optional[Dict[str, Any]] = None,
        work_dir: str = "ag2_workspace",
        max_rounds: int = 10,
    ):
        self.analyst_config = analyst_config
        self.critic_config = critic_config
        self.proxy_config = proxy_config or analyst_config
        self.work_dir = work_dir
        self.max_rounds = max_rounds
        os.makedirs(work_dir, exist_ok=True)

    def run_task(
        self,
        task_id: str,
        task_description: str,
        dataset_path: str,
        dataset_info: str = "",
    ) -> Dict[str, Any]:
        try:
            import autogen
        except ImportError:
            return {"task_id": task_id, "success": False, "rounds": 0, "duration_sec": 0,
                    "conversation": [], "final_answer": "", "error": "AG2 no instalado"}

        analyst = create_analyst(self.analyst_config)
        critic = create_critic(self.critic_config)
        user_proxy = create_user_proxy(self.proxy_config)

        if not dataset_info and os.path.exists(dataset_path):
            try:
                import pandas as pd
                df = pd.read_csv(dataset_path)
                dataset_info = (
                    f"Columnas: {list(df.columns)}\n"
                    f"Tipos: {dict(df.dtypes)}\n"
                    f"Primeras 5 filas:\n{df.head().to_string()}"
                )
            except Exception:
                dataset_info = f"Dataset en: {dataset_path}"

        initial_message = f"""\
TAREA #{task_id}: {task_description}

Dataset: {dataset_path}

{dataset_info}

INSTRUCCIONES:
1. El Analista debe realizar el análisis solicitado.
2. El Crítico debe revisar y aprobar o señalar errores.
3. Si el Crítico rechaza, el Analista corrige y presenta de nuevo.
4. El proceso termina cuando el Crítico responde "APROBADO".
"""

        groupchat = autogen.GroupChat(
            agents=[user_proxy, analyst, critic],
            messages=[],
            max_round=self.max_rounds,
            speaker_selection_method="round_robin",
            allow_repeat_speaker=False,
        )

        manager = autogen.GroupChatManager(
            groupchat=groupchat,
            llm_config=self.proxy_config,
        )

        start_time = time.time()
        try:
            user_proxy.initiate_chat(manager, message=initial_message, clear_history=True)
            elapsed = time.time() - start_time

            conversation = [
                {"role": msg.get("name", "unknown"), "content": msg.get("content", "")}
                for msg in groupchat.messages
            ]

            consensus = any("APROBADO" in msg["content"] for msg in conversation)

            final_answer = ""
            for msg in reversed(conversation):
                if msg["role"] == "Analista":
                    final_answer = msg["content"]
                    break

            return {
                "task_id": task_id,
                "success": consensus,
                "rounds": len(conversation),
                "duration_sec": elapsed,
                "conversation": conversation,
                "final_answer": final_answer,
                "error": None,
            }
        except Exception as e:
            elapsed = time.time() - start_time
            return {
                "task_id": task_id,
                "success": False,
                "rounds": 0,
                "duration_sec": elapsed,
                "conversation": [],
                "final_answer": "",
                "error": str(e),
            }


if __name__ == "__main__":
    config = get_llm_config("qwen3:8b", temperature=0.0, seed=42)
    experiment = AG2Experiment(config, config, max_rounds=10)
    print("AG2Experiment inicializado.")
    print(f"Work dir: {experiment.work_dir}")
    print(f"Max rounds: {experiment.max_rounds}")
