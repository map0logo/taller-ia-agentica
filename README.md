# Introducción a la IA Agéntica con Herramientas de Código Abierto

Curso intensivo de 3 semanas (24 horas) sobre sistemas agénticos basados en LLMs, construido íntegramente con herramientas *open source* y modelos *open weights*. Los agentes se abordan como **sistemas estocásticos** cuyos outputs pueden medirse, controlarse y evaluarse cuantitativamente — pensado para estudiantes de Estadística y carreras STEM afines.

> 🧭 **Filosofía del curso:** cero llamadas a APIs comerciales cerradas. Todo se ejecuta en local (o en capas gratuitas de cómputo en la nube), con reproducibilidad estricta como requisito de entrega, no como opción.

---

## Índice

- [¿Qué vas a construir?](#qué-vas-a-construir)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Requisitos previos](#requisitos-previos)
- [Instalación rápida](#instalación-rápida)
- [Modelos base recomendados](#modelos-base-recomendados)
- [Contenido semana a semana](#contenido-semana-a-semana)
- [Evaluación](#evaluación)
- [Enfoque de Ciencia Abierta](#enfoque-de-ciencia-abierta)
- [Cómo citar / contribuir](#cómo-citar--contribuir)
- [Licencia](#licencia)

---

## ¿Qué vas a construir?

A lo largo de tres semanas, cada estudiante diseña, evalúa y libera un **agente científico** capaz de razonar, usar herramientas (Python REPL, `scipy.stats`, lectura de CSV) y autoevaluarse, todo corriendo sobre modelos de lenguaje abiertos ejecutados localmente con Ollama. El curso cierra con un mini-proyecto final documentado con el mismo rigor que un artefacto de investigación reproducible: entorno congelado, semillas registradas, intervalos de confianza *bootstrap* y licencia abierta.

## Estructura del repositorio

```
.
├── README.md                  # Este archivo
├── PROGRAMA.md                 # Programa completo del curso (objetivos, cronograma, rúbrica)
├── environment/
│   ├── pyproject.toml        # Dependencias de Python congeladas
│   └── environment.yml         # Alternativa para Conda
├── semana-1-fundamentos-react/
│   ├── teoria/
│   ├── laboratorio/
│   └── tarea/
├── semana-2-multiagente-grafos/
│   ├── teoria/
│   ├── laboratorio/
│   └── tarea/
├── semana-3-evaluacion-proyecto-final/
│   ├── teoria/
│   ├── laboratorio/
│   └── proyecto-final/
├── recursos/
│   ├── papers.md                # Lecturas obligatorias con enlaces a arXiv
│   ├── herramientas.md          # Frameworks, repos y guías de referencia
│   └── datasets.md              # Datasets abiertos sugeridos para los laboratorios
├── LICENSE
└── CITATION.cff
```

> Cada carpeta de semana incluye su propio `README.md` con instrucciones específicas de esa sesión.

## Requisitos previos

- Python 3.11+
- Git
- [Ollama](https://ollama.com) instalado localmente
- Al menos 8 GB de VRAM (o RAM unificada) para el modelo principal; ver alternativas ligeras más abajo si tu equipo tiene menos recursos
- Conocimientos previos de estadística descriptiva y Python básico

No se requiere GPU dedicada: todos los laboratorios están probados también en CPU y en el nivel gratuito de Google Colab.

## Instalación rápida

```bash
# 1. Clonar el repositorio
git clone <URL-DEL-REPOSITORIO>
cd <NOMBRE-DEL-REPOSITORIO>

# 2. Crear el entorno virtual e instalar dependencias
uv sync

# 3. Activar el entorno virtual
source .venv/bin/activate          # En Windows: .venv\Scripts\activate

# 4. Instalar Ollama (si aún no lo tienes)
#    Instrucciones detalladas en https://ollama.com/download

# 5. Descargar el modelo principal del curso
ollama pull qwen3:8b

# 6. Verificar la instalación
ollama run qwen3:8b "Explica qué es un intervalo de confianza en una frase"
```

## Modelos base recomendados

> El ecosistema de modelos abiertos evoluciona rápido. Antes de cada cohorte, verifica la [librería de Ollama](https://ollama.com/library) y el [Hub de Hugging Face](https://huggingface.co/models) por si hay una versión más reciente y adecuada.

| Rol | Modelo | Licencia | Comando |
|---|---|---|---|
| Motor principal del agente | Qwen3 8B | Apache 2.0 | `ollama pull qwen3:8b` |
| Hardware limitado | Qwen3 4B / 1.7B | Apache 2.0 | `ollama pull qwen3:4b` |
| Razonamiento / Self-Consistency (Semana 3) | DeepSeek-R1-Distill-Qwen-7B | MIT | `ollama pull deepseek-r1:7b` |
| Juez independiente (Semana 3) | Phi-4 14B | MIT | `ollama pull phi4` |
| Mayor calidad / ≥16 GB VRAM | Mistral Small 3.1 | Apache 2.0 | `ollama pull mistral-small3.1` |

Detalle completo y justificación de cada elección en [`PROGRAMA.md`](./PROGRAMA.md#21-modelos-base-recomendados-actualizado-a-julio-de-2026).

## Contenido semana a semana

| Semana | Tema | Entregable |
|---|---|---|
| [1 — Fundamentos y ReAct](./semana-1-fundamentos-react) | LLMs como motores estocásticos, control de temperatura/top-p, agente ReAct desde cero | Cuaderno de variabilidad por temperatura (15 %) |
| [2 — Multi-agente y grafos](./semana-2-multiagente-grafos) | LangGraph, sistemas Analista/Crítico, diseño de *benchmarks* propios | Grafo multi-agente reproducible + mini-benchmark (25 %) |
| [3 — Evaluación y proyecto final](./semana-3-evaluacion-proyecto-final) | IC *bootstrap*, Self-Consistency, empaquetado con Gradio | Mini-proyecto final agéntico (60 %) |

El programa completo, con el desglose hora a hora y los objetivos de aprendizaje, está en [`PROGRAMA.md`](./PROGRAMA.md).

## Evaluación

La calificación se basa en el desarrollo incremental de un mini-proyecto agéntico de código abierto — no hay exámenes teóricos tradicionales. El proyecto final se evalúa en cuatro dimensiones: **funcionalidad técnica (30 %)**, **reproducibilidad (25 %)**, **evaluación cuantitativa (25 %)** y **apertura / activismo de código abierto (20 %)**. Rúbrica completa en [`PROGRAMA.md`](./PROGRAMA.md#4-sistema-de-evaluación-y-entregables).

## Enfoque de Ciencia Abierta

Este repositorio y todo el trabajo que produzca deben cumplir:

- **Licencia OSI** (MIT o Apache 2.0) en cada entregable.
- **Reproducibilidad en un clic:** entorno congelado, semillas documentadas y el *digest* exacto del modelo usado.
- **Cero dependencias de APIs comerciales cerradas.**
- **Datos y benchmarks publicados abiertamente**, nunca protegidos por barreras comerciales.

## Cómo citar / contribuir

Si usas este material, por favor cítalo usando el archivo [`CITATION.cff`](./CITATION.cff). Las correcciones y mejoras son bienvenidas vía *pull request*; para cambios grandes, abre primero un *issue* describiendo la propuesta.

## Licencia

Este repositorio se publica bajo licencia [MIT](./LICENSE), salvo que se indique lo contrario en un archivo o carpeta específica.