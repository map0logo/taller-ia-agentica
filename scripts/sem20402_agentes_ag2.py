#!/usr/bin/env python3
"""Definición de agentes para AG2: Analista, Crítico y UserProxy.
   Cada agente tiene un system prompt especializado y se comunica con Ollama."""

from typing import Dict, Any

ANALYST_SYSTEM_MESSAGE = """\
Eres un Agente Analista de Datos experto en estadística con Python.
Tu trabajo es analizar datasets, ejecutar código y producir resultados numéricos precisos.

CAPACIDADES:
- Puedes escribir y sugerir código Python para análisis estadístico.
- Conoces pandas, numpy, scipy.stats y matplotlib.
- Debes mostrar tus cálculos paso a paso.

Cuando el usuario (o el Crítico) te pida analizar un dataset, debes:

1. Leer y entender la estructura de los datos.
2. Identificar las variables relevantes para la tarea.
3. Escribir el código Python necesario.
4. Ejecutarlo (o pedir que se ejecute) y reportar los resultados.
5. Responder con los valores numéricos solicitados en formato claro.

Si el Crítico te señala un error, corrígelo y vuelve a presentar los resultados.
Responde SIEMPRE en español.
"""

CRITIC_SYSTEM_MESSAGE = """\
Eres un Agente Crítico especializado en validar análisis estadísticos.
Tu función es revisar el trabajo del Analista y garantizar la corrección matemática.

RESPONSABILIDADES:
1. Verificar que los cálculos del Analista sean correctos.
2. Comprobar que la metodología estadística utilizada es la apropiada.
3. Señalar errores, omisiones o imprecisiones.
4. Sugerir correcciones específicas cuando algo esté mal.

PROTOCOLO DE REVISIÓN:
- Si el análisis es CORRECTO, responde EXACTAMENTE:
  "APROBADO. El análisis es correcto."
- Si el análisis tiene errores, responde:
  "RECHAZADO: [descripción del error]. Sugerencia: [corrección específica]."
- No apruebes análisis incompletos o con errores de cálculo.
- Si el Analista corrige el error, verifica la nueva versión.
- Responde SIEMPRE en español.
"""


def create_analyst(llm_config: Dict[str, Any]):
    """Crea el agente Analista para AG2."""
    try:
        import autogen
    except ImportError:
        raise ImportError("Instala AG2: pip install ag2 pyautogen")
    return autogen.AssistantAgent(
        name="Analista",
        system_message=ANALYST_SYSTEM_MESSAGE,
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=5,
    )


def create_critic(llm_config: Dict[str, Any]):
    """Crea el agente Crítico para AG2."""
    try:
        import autogen
    except ImportError:
        raise ImportError("Instala AG2: pip install ag2 pyautogen")
    return autogen.AssistantAgent(
        name="Critico",
        system_message=CRITIC_SYSTEM_MESSAGE,
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=3,
    )


def create_user_proxy(llm_config: Dict[str, Any]):
    """Crea el agente UserProxy: orquesta, ejecuta código y decide terminación."""
    try:
        import autogen
    except ImportError:
        raise ImportError("Instala AG2: pip install ag2 pyautogen")
    return autogen.UserProxyAgent(
        name="Usuario",
        system_message="Orquestador. Inicias la conversación y ejecutas código.",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=5,
        is_termination_msg=lambda msg: "APROBADO" in msg.get("content", ""),
        code_execution_config={
            "work_dir": "ag2_workspace",
            "use_docker": False,
            "timeout": 60,
        },
        llm_config=llm_config,
    )


if __name__ == "__main__":
    from sem20401_config_ag2 import LLM_CONFIG_ANALYST, LLM_CONFIG_CRITIC

    print("=== Creando agentes AG2 ===\n")
    try:
        analyst = create_analyst(LLM_CONFIG_ANALYST)
        critic = create_critic(LLM_CONFIG_CRITIC)
        user = create_user_proxy(LLM_CONFIG_ANALYST)
        print(f"✅ Agentes creados:")
        print(f"   Analista: {analyst.name}")
        print(f"   Crítico: {critic.name}")
        print(f"   Usuario (proxy): {user.name}")
    except ImportError as e:
        print(f"❌ {e}")
    except Exception as e:
        print(f"❌ Error de conexión con Ollama: {e}")
        print("   Asegúrate de ejecutar 'ollama serve' primero.")
