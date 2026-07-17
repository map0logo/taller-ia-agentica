# Introducción a la IA Agéntica con Herramientas de Código Abierto

**Programa del curso**

---

## 1. Información General y Objetivos de Aprendizaje

| | |
|---|---|
| **Nombre del curso** | Introducción a la IA Agéntica con Herramientas de Código Abierto |
| **Duración** | 3 semanas · 24 horas totales (4 h de clase presencial/laboratorio + 4 h de trabajo autónomo por semana) |
| **Dirigido a** | Estudiantes de la Licenciatura en Estadística (principalmente) y carreras STEM afines (Ciencia de Datos, Computación, Matemáticas) |
| **Modalidad de evaluación** | Desarrollo incremental de un mini-proyecto agéntico de código abierto; sin exámenes teóricos tradicionales |

### Resumen y justificación desde la Ciencia Abierta

La llegada de los sistemas agénticos basados en Modelos de Lenguaje (LLMs) marca un cambio de paradigma: se pasa de la generación pasiva de texto a sistemas autónomos capaces de razonar, planificar y ejecutar herramientas en bucles cerrados. Para la comunidad estadística y científica, adoptar este avance desde una postura de **activismo de código abierto** es crucial: los modelos comerciales cerrados operan como cajas negras cuyas arquitecturas, sesgos y pesos cambian sin previo aviso, lo que erosiona la reproducibilidad científica.

Este curso intensivo trata a los LLMs como **sistemas estocásticos** cuyos outputs presentan distribuciones de probabilidad medibles, controlables y evaluables cuantitativamente. Utilizando exclusivamente *open weights* y *open source*, y bajo los principios de transparencia, trazabilidad y reproducibilidad total, los estudiantes diseñarán, implementarán y evaluarán flujos agénticos soberanos aplicados a tareas de análisis estadístico y científico de datos.

### Objetivos de Aprendizaje

Al finalizar el curso, el estudiante será capaz de:

1. **Autonomía tecnológica y reproducibilidad verificable.** Desplegar, cuantizar y ejecutar LLMs de código abierto de forma local en hardware restringido, eliminando la dependencia de APIs comerciales cerradas, y diseñar experimentos donde cada ejecución quede controlada por semillas, *environment locks* y metadatos que permitan a un tercero replicar los resultados exactos.
2. **Diseño estadístico de sistemas agénticos.** Modelar el flujo de razonamiento de un agente (patrones ReAct, planificación, memoria y colaboración multi-agente) controlando las variables de aleatoriedad inherentes al muestreo probabilístico del modelo (temperatura, top-p, top-k).
3. **Evaluación científica y reproducibilidad cuantitativa.** Implementar metodologías de *benchmarking* y técnicas de muestreo estadístico (Bootstrap, Self-Consistency) para medir el rendimiento, la varianza y la tasa de alucinación de un agente con un nivel de confianza estadística dado.

---

## 2. Stack Tecnológico Sugerido

Todo el ecosistema del curso se basa en herramientas libres, ejecutables localmente o en capas gratuitas de cómputo en la nube, para que cualquier estudiante pueda replicarlo sin presupuesto corporativo.

| Categoría | Herramientas / Modelos (100% Open Source / Open Weights) | Propósito |
|---|---|---|
| **Inferencia local** | **Ollama**, `llama.cpp` | Servir modelos localmente vía API REST compatible con OpenAI, sin conexión a internet |
| **Modelos base** *(ver detalle y justificación en 2.1)* | **Qwen3** (8B / 4B / 1.7B), **DeepSeek-R1-Distill-Qwen-7B**, **Phi-4** (14B), **Mistral Small 3.1** (24B) | Motor de razonamiento y *tool calling* del agente |
| **Orquestación de agentes** | **LangGraph** (control explícito de estados lineales y cíclicos), **CrewAI** (abstracciones multi-agente basadas en roles), **AG2** (continuación comunitaria de AutoGen, conversación multi-agente) | Diseño de flujos ReAct, grafos de estado y sistemas multi-agente |
| **Inferencia y tokenización** | Hugging Face `transformers`, `accelerate`, `bitsandbytes` | Carga de modelos, cuantización, análisis de probabilidades y *logprobs* |
| **Herramientas para agentes** | Python REPL, calculadora simbólica, lector CSV con `pandas`, búsqueda web con `duckduckgo-search` (MIT) | Ampliación de las capacidades del agente |
| **Métricas y análisis** | `scipy`, `numpy`, `pandas`, `scikit-learn`, `ragas` (evaluación de agentes/RAG), `bootstrapped` (intervalos de confianza) | Cálculo de IC, exactitud, F1 y métricas de fidelidad |
| **Seguimiento experimental** | `mlflow` o archivos JSON estructurados + `git` | Registro de hiperparámetros, semillas y resultados |
| **Demo y despliegue** | Gradio | Interfaces web locales para prototipos |
| **Entorno de desarrollo** | Python 3.11+, Jupyter Notebooks, VS Code, Google Colab (GPU T4 gratuita) | Desarrollo sin coste de infraestructura |
| **Infraestructura abierta** | Repositorios de Hugging Face (Datasets y Spaces), GitHub | Control de versiones científico y distribución abierta |

### 2.1 Modelos base recomendados (actualizado a julio de 2026)

> El ecosistema de modelos abiertos evoluciona muy rápido: se recomienda verificar la [librería de Ollama](https://ollama.com/library) y el [Hub de Hugging Face](https://huggingface.co/models) antes de cada cohorte, ya que estas referencias pueden quedar desactualizadas en pocos meses.

| Rol en el curso | Modelo | Tamaño | Licencia | Repo Hugging Face | Comando Ollama |
|---|---|---|---|---|---|
| **Motor principal del agente** | Qwen3 | 8B | Apache 2.0 | `Qwen/Qwen3-8B` | `ollama pull qwen3:8b` |
| **Alternativa para hardware muy limitado** (portátiles sin GPU dedicada) | Qwen3 | 4B / 1.7B | Apache 2.0 | `Qwen/Qwen3-4B`, `Qwen/Qwen3-1.7B` | `ollama pull qwen3:4b` |
| **Especialista en razonamiento y matemáticas** (Self-Consistency, Semana 3) | DeepSeek-R1-Distill-Qwen | 7B | MIT | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `ollama pull deepseek-r1:7b` |
| **Modelo "Juez" independiente** (evita sesgo de autoevaluación al validar al agente principal) | Phi-4 | 14B | MIT | `microsoft/phi-4` | `ollama pull phi4` |
| **Opción de mayor calidad / soberanía de datos** (equipos con ≥16 GB VRAM) | Mistral Small 3.1 | 24B | Apache 2.0 | `mistralai` (org en HF) | `ollama pull mistral-small3.1` |

**Justificación de la elección:** Qwen3 se prioriza como modelo principal por su fiabilidad de *tool calling* nativo (probado específicamente en flujos LangGraph/CrewAI) y su huella reducida en Q4_K_M (~5 GB), lo que lo hace viable en el hardware restringido típico de un laboratorio universitario. DeepSeek-R1-Distill y Phi-4 se incorporan para las semanas de evaluación estadística: el primero por su desempeño superior en tareas matemáticas al usarse con *Self-Consistency*, y el segundo como "juez" de una familia de modelos distinta a la del agente evaluado, evitando el sesgo de que un modelo se autoevalúe. Todas las licencias (Apache 2.0 / MIT) son compatibles con el requisito de activismo de código abierto del curso.

---

## 3. Cronograma Detallado Semana a Semana

### Semana 1: LLMs Locales como Motores Estocásticos y Primeros Pasos con Herramientas (ReAct)

**Tema central:** El LLM como motor estocástico de predicción de tokens. Arquitectura Transformer y tokenización. Control de hiperparámetros probabilísticos (temperatura, top-p, top-k) e interpretación de `logprobs`/entropía como medida de incertidumbre. El patrón *Reasoning and Acting* (ReAct) y la filosofía de *tool-augmented LLMs*.

**Desglose de las 4 horas de clase**

- **Hora 1 — Teoría interactiva:** de la distribución de probabilidad de tokens al agente autónomo. Demostración en vivo de la naturaleza estocástica (mismo *prompt*, distintas salidas) y del rol del muestreador y sus hiperparámetros.
- **Hora 2 — Laboratorio guiado:** instalación de Ollama y descarga de los modelos base (Qwen3 8B como principal). Ejecución de *prompts* idénticos con distintas semillas y temperaturas; recolección de las secuencias generadas en un DataFrame para su análisis posterior.
- **Hora 3 — Teoría:** *function calling* y formato JSON estructurado. Introducción a LangGraph (estados, nodos, bordes) y al bucle Pensamiento → Acción → Observación. Manejo determinista de errores de *parsing*.
- **Hora 4 — Laboratorio guiado:** construcción de un agente ReAct desde cero (sin *frameworks*), conectando el modelo local a funciones matemáticas básicas creadas en clase; luego su equivalente mínimo en LangGraph con una herramienta de calculadora.

**Desglose de las 4 horas de trabajo autónomo**

- *Lectura obligatoria:* Yao, S., et al. (2022). *"ReAct: Synergizing Reasoning and Acting in Language Models"* (arXiv, acceso abierto).
- *Actividad práctica reproducible:*
  1. Desarrollar un script en Python que ejecute un agente capaz de resolver problemas estadísticos usando funciones de `scipy.stats` como herramientas.
  2. Correr el mismo *prompt* 20 veces a temperatura T = 0.0 y 20 veces a T = 0.8, fijando una semilla global y documentando cómo afecta (o no) a la reproducibilidad de la salida.
  3. Registrar el *digest* SHA256 exacto del modelo y del build de Ollama utilizados.
- *Entregable:* Repositorio de GitHub con el código, el archivo `pyproject.toml` congelado y un breve análisis estadístico (con `pandas`) de la varianza en las respuestas del agente según la temperatura.

**Enfoque de Ciencia Abierta:** *Cuantificación de la incertidumbre y reproducibilidad estricta.* Cada estudiante documenta en su repositorio el *lock file* del entorno, la semilla fijada y el *digest* del modelo, mostrando cómo la aleatoriedad del muestreo de tokens afecta la toma de decisiones del agente.

---

### Semana 2: Sistemas Multi-Agente, Gestión de Estados Gráficos y Evaluación Cuantitativa

**Tema central:** Teoría de grafos aplicada a la IA (DAGs y ciclos de retroalimentación). Bucle ReAct en profundidad y estrategias avanzadas (*Plan-and-Solve*, *Reflexion*, memoria a largo plazo). Colaboración multi-agente: coordinación jerárquica vs. coreografía descentralizada; el consenso como inferencia estadística. Diseño de *benchmarks* de agentes y métricas de evaluación (tasa de éxito, exactitud, eficiencia).

**Desglose de las 4 horas de clase**

- **Hora 1 — Teoría:** grafos dirigidos acíclicos y ciclos en sistemas multi-agente. Esquema de trazabilidad (registro en JSON) de cada paso del bucle ReAct.
- **Hora 2 — Teoría y taller de diseño:** introducción a *benchmarks* de agentes (GAIA, AgentBench adaptado a entornos abiertos). Diseño colectivo de un mini-*benchmark* de 5 tareas de análisis estadístico, con respuestas de referencia (*ground truth*) deterministas.
- **Hora 3 — Laboratorio guiado:** implementación con **LangGraph** de un sistema de dos agentes — un *"Agente Analista de Datos"* (genera código estadístico y ejecuta Python REPL/lector de CSV) y un *"Agente Crítico/Validador"* (revisa el código y la consistencia matemática antes del output final) — sobre las tareas del mini-*benchmark*.
- **Hora 4 — Laboratorio guiado:** incorporación de un segundo esquema de revisión con **AG2** (continuación comunitaria de AutoGen), donde el agente "analista" y un agente "crítico" dialogan hasta converger en una respuesta consensuada; se registra la conversación completa.

**Desglose de las 4 horas de trabajo autónomo**

- *Actividad práctica reproducible:*
  1. Expandir el mini-*benchmark* de clase a 10 tareas (compartido en un archivo JSON público, con *JSON Schema* documentado).
  2. Construir un sistema multi-agente que tome un dataset abierto (Hugging Face Hub, Open-Sci o Kaggle), realice un análisis descriptivo automatizado y guarde gráficos estadísticos reproducibles.
  3. Ejecutar el agente ReAct sobre las 10 tareas, almacenando cada traza en una carpeta `traces/` en formato JSON; calcular la tasa de éxito y analizar los errores (¿de herramienta, de razonamiento o de formato?).
  4. Repetir el experimento con dos semillas distintas para cuantificar la variabilidad del rendimiento.
- *Entregable:* Script orquestado ejecutable en un solo comando, con un `pyproject.toml` estricto que garantice reproducibilidad en otra máquina, más una tabla de éxito por tarea y una discusión cualitativa de los fallos.

**Enfoque de Ciencia Abierta:** *Trazabilidad del razonamiento y benchmarking abierto.* Se exportan los logs de los estados del grafo en JSON para que cualquier científico pueda auditar los pasos del sistema, y se publica el *benchmark* construido bajo el principio de que los sistemas de evaluación no deben estar protegidos por barreras comerciales.

---

### Semana 3: Reproducibilidad, Cuantificación de la Incertidumbre y Proyecto Final

**Tema central:** Evaluación estadística formal del rendimiento de agentes: intervalos de confianza *bootstrap* para la tasa de éxito y pruebas de permutación para comparar dos agentes. Incertidumbre en el razonamiento: *Self-Consistency* (múltiples ejecuciones y voto mayoritario), calibración de probabilidades y entropía de la secuencia generada. Reproducibilidad total (semillas, *checkpoints*, licenciamiento abierto) y principios FAIR aplicados a agentes.

**Desglose de las 4 horas de clase**

- **Hora 1 — Teoría con taller:** métodos de remuestreo para la tasa de éxito; cálculo de IC *bootstrap* del 95 % con `scipy.stats.bootstrap`. Comparación de la variabilidad debida a la semilla del modelo vs. la de la herramienta.
- **Hora 2 — Teoría y debate:** licencias abiertas y ética de la IA agéntica. Diseño de pruebas de hipótesis para comparar agentes. Estudio de caso sobre transparencia y reproducibilidad en publicaciones científicas.
- **Hora 3 — Laboratorio guiado:** creación de un pipeline de evaluación automatizado con un modelo "Juez" local (Phi-4, de una familia distinta al agente evaluado) configurado con métricas estrictas de precisión estadística y fidelidad (*groundedness*). Se ejecuta el agente de la Semana 2 treinta veces con semillas distintas, se calcula la tasa de éxito promedio y su IC *bootstrap*, y se implementa *Self-Consistency* con 5 cadenas de razonamiento (T > 0, voto por la respuesta matemática más frecuente), evaluando su impacto en la reducción del error.
- **Hora 4 — Laboratorio guiado:** empaquetado del agente en una aplicación Gradio que carga un CSV y devuelve un análisis estadístico automático (descripción, correlaciones, gráfico), desplegada localmente. Generación de `pyproject.toml` y, opcionalmente, un `Dockerfile` básico.

**Desglose de las 4 horas de trabajo autónomo — Mini-proyecto final**

- **Objetivo:** diseñar y liberar un agente científico de análisis estadístico exploratorio automatizado (por ejemplo, *StatAgent-OSS*, o un agente que automatice la selección de modelos de regresión / verificación de supuestos estadísticos).
- **Requisitos técnicos:**
  - Usar exclusivamente los modelos definidos en la sección 2.1 (Qwen3 como motor principal) mediante Ollama y LangGraph.
  - El agente debe tener al menos dos herramientas (p. ej. Python REPL y generador de gráficos con `matplotlib`).
  - Debe aceptar una ruta de archivo CSV y producir un `informe.md` con estadísticas descriptivas, una visualización y una interpretación en lenguaje natural.
- **Requisitos de evaluación cuantitativa:**
  - Construir un conjunto de prueba propio (3-5 CSVs sintéticos, incluidos en el repositorio) con *ground truth* de los valores descriptivos.
  - Ejecutar el agente 20 veces con semillas diferentes y reportar: tasa de éxito, IC *bootstrap* del 95 % y un histograma de la cantidad de pasos de razonamiento.
- **Documentación y apertura:**
  - `README.md` con instrucciones de instalación, uso y reproducción exacta (incluyendo el *digest* del modelo).
  - Archivo `LICENSE` (Apache 2.0 o MIT) y, recomendado, `CITATION.cff`.
  - Un `paper.md` breve (estilo pre-impresión) que describa el diseño del agente, las decisiones de arquitectura, la evaluación y una reflexión sobre la reproducibilidad.
- **Entrega:** repositorio público de GitHub. Se valora (opcional) la generación de un DOI a través de Zenodo.

**Enfoque de Ciencia Abierta:** el proyecto final se convierte en un artefacto científico abierto — modelo de código, datos de evaluación y resultados auditables. La sesión de cierre incluye una **revisión por pares abierta**: cada estudiante ejecuta el agente de un compañero e intenta reproducir sus métricas usando únicamente su documentación, institucionalizando el *logging* determinista como práctica estándar.

---

## 4. Sistema de Evaluación y Entregables

La calificación se basa en la progresión desde la experimentación individual hasta la liberación de un producto de IA abierto y reproducible. No hay exámenes teóricos tradicionales: el código ejecutable y su sustento estadístico son la evidencia de aprendizaje.

### Estructura de calificación

| Componente | Peso | Descripción |
|---|---|---|
| Entregable Semana 1 | 15 % | Cuaderno de variabilidad estocástica por temperatura, con registro de semillas y entorno; se evalúa la corrección estadística de los histogramas y la calidad del `README.md`. |
| Entregable Semana 2 | 25 % | Grafo multi-agente reproducible de análisis de datos y mini-*benchmark*; se valora el rigor en la medición (múltiples semillas, análisis de errores) y la organización del repositorio. |
| Mini-proyecto final | 60 % | Agente científico completo, documentado y con evaluación estadística (ver rúbrica abajo). |

### Rúbrica del mini-proyecto final

| Criterio | Peso | Qué se evalúa |
|---|---|---|
| **Funcionalidad y rigor técnico** | 30 % | Uso correcto de los estados en LangGraph, control preciso de los parámetros de inferencia local, modularidad y manejo adecuado de excepciones cuando el LLM falla. |
| **Reproducibilidad** | 25 % | Entorno congelado (`pyproject.toml`/`pyproject.toml`), semillas documentadas, *digest* del modelo, ejecución en un solo comando. |
| **Evaluación cuantitativa** | 25 % | Calidad de los IC *bootstrap*, impacto de *Self-Consistency*, visualizaciones e interpretación de resultados. |
| **Apertura y activismo de código abierto** | 20 % | Licencia OSI (MIT/Apache 2.0), ausencia total de llamadas a APIs comerciales cerradas, documentación que permita a un tercero clonar y ejecutar el sistema sin costos adicionales, dataset/benchmark publicado. |

### Requisitos estrictos del entregable final (checklist)

1. **Licencia abierta:** archivo `LICENSE` bajo MIT o Apache 2.0; se recomienda incluir `CITATION.cff`.
2. **Reproducibilidad en un clic:** el `README.md` debe contener las instrucciones exactas de instalación de Ollama, descarga del modelo específico utilizado (con su *digest*) y los comandos para correr el agente localmente de inicio a fin.
3. **Reporte de validación estadística:** un Jupyter Notebook ("ficha técnica" del agente) que demuestre cuantitativamente (gráficas, IC, pruebas estadísticas básicas) la confiabilidad del agente ante fallos o alucinaciones.
4. **`paper.md`:** descripción breve, estilo pre-impresión, del diseño, la evaluación y la reproducibilidad del agente.
5. **Conjunto de prueba propio:** CSVs sintéticos o benchmark en JSON con *ground truth*, incluido y documentado en el repositorio.
6. **Entrega:** repositorio público de GitHub; DOI vía Zenodo opcional pero recomendado.

---

## 5. Cursos y Talleres de Acceso Abierto de Referencia

**Hugging Face AI Agents Course** ([huggingface.co/learn/agents-course](https://huggingface.co/learn/agents-course)) — Estándar de oro actual para la enseñanza abierta de agentes: curso interactivo, comunitario y gratuito, construido con `smolagents` y modelos abiertos (Llama, Mistral, Phi). Su Unidad 2 profundiza en arquitecturas con LangGraph; su Bonus Unit 2 cubre evaluación y observabilidad de agentes, y el proyecto final evalúa agentes contra el *benchmark* GAIA (Unidad 4), lo cual encaja directamente con el enfoque estadístico de este curso. No profundiza, sin embargo, en tratamiento estadístico de la incertidumbre ni en IC — ese es el aporte diferencial de nuestro programa.

**LangGraph Ollama Tutorial** (repositorio de GitHub por Abhinaav Ramesh) y **LangGraph Academy** ([academy.langchain.com](https://academy.langchain.com/courses/intro-to-langgraph)) — Guías "notebook por notebook" y en video para construir sistemas agénticos con **LangGraph + Ollama** y modelos locales, con cero dependencias de la nube: desde el patrón ReAct básico escrito desde cero hasta persistencia de memoria, *human-in-the-loop*, *time travel* para depuración y flujos de autorreflexión (*Self-RAG*, *Adaptive RAG*).

**Patrones de diseño multi-agente (DeepLearning.AI)** — Curso corto y gratuito que explora patrones de conversación entre agentes, reflexión y *nested chat*, directamente aplicables a la Semana 2. Las demos originales usaban AutoGen; dado que ese proyecto pasó a modo mantenimiento, se recomienda seguir los patrones con **AG2**, su continuación comunitaria bajo Apache 2.0.

**Guías de inferencia local** (Local AI Master, freeCodeCamp) — Talleres prácticos que cubren la transición de comandos simples en terminal (`ollama run`) a bucles cerrados en Python con *tool calling* nativo usando modelos abiertos.

**Comunidad "Open-Source AI Agents"** — Repositorios curados como *Awesome-LLM-Agent* y talleres de conferencias abiertas (FAccT, SciPy, FOSDEM), fuente de ideas para *benchmarks* abiertos y diseño de agentes para tareas científicas.

---

## 6. Recursos Fundamentales del Curso (The Backbone)

### A. Papers científicos esenciales (lecturas de trabajo autónomo, todos de acceso abierto en arXiv)

1. **Yao, S., et al. (2022).** *"ReAct: Synergizing Reasoning and Acting in Language Models."* Paper fundacional del bucle de razonamiento + acción implementado en las semanas 1-2.
2. **Wang, Y., et al. (2022).** *"Self-Consistency Improves Chain of Thought Reasoning in Language Models."* Base para la cuantificación de incertidumbre mediante múltiples muestreos (Semana 3).
3. **Mialon, G., et al. (2023).** *"GAIA: A Benchmark for General AI Assistants."* Metodología para un entorno de pruebas estricto, reproducible y cuantificable (Semana 2).
4. **Mialon, G., et al. (2023).** *"Augmented Language Models: a Survey."* Contextualiza por qué los agentes necesitan herramientas externas y memoria.
5. **Liu, X., et al. (2023).** *"AgentBench: Evaluating LLMs as Agents."* Metodología rigurosa para construir conjuntos de prueba y evaluar agentes (Semana 3).
6. **Wu, Q., et al. (2024).** *"AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation."* Marco conceptual para el diseño de sistemas multi-agente de la Semana 2 (nota: el proyecto original está hoy en modo mantenimiento; su desarrollo activo continúa en **AG2**, bajo gobernanza comunitaria y licencia Apache 2.0).
7. **Bubeck, S., et al. (2023).** *"Sparks of Artificial General Intelligence: Early experiments with GPT-4"* (sección sobre *tool use* y *coding*). Aunque estudia un modelo cerrado, sus tareas de análisis de datos inspiran el mini-*benchmark* del curso.
8. **Documentación de Hugging Face sobre *agents* y *tools*.** Introducción pedagógica a la llamada de funciones y *token streaming*.

### B. Repositorios de código y frameworks core

- **LangGraph** (`langchain-core` / `langchain-ollama`) — Único framework que modela los flujos agénticos como máquinas de estado explícitas, con control determinista de ciclos de retroalimentación. Crucial para la Semana 2.
- **Ollama y `llama.cpp`** — Infraestructura base para inferencia local reproducible en CPU o GPUs estándar.
- **AG2** (`ag2ai/ag2`, Apache 2.0) — Continuación comunitaria de AutoGen; notebooks de referencia para patrones de dos agentes (analista + crítico) y *GroupChat*.
- **Ragas** — Framework *open source* para medir cuantitativamente fidelidad, relevancia y precisión del contexto en agentes, transformando las respuestas en datos analizables estadísticamente (Semana 3).
- **MLflow Tracking** — Registro automático de experimentos: semillas, parámetros y métricas.
- **Bootstrapped** (`facebookincubator/bootstrapped`) — Cálculo simple de intervalos de confianza *bootstrap* sobre métricas de éxito (Semana 3).

### C. Datasets para laboratorios

- **Hugging Face Datasets** — Se recomienda usar la librería `datasets` para extraer conjuntos de datos directamente desde el Hub (finanzas, clima, salud pública) y así trabajar sobre entornos de datos reales y abiertos.

### D. Guías complementarias sobre la filosofía del curso

- **FAIR Principles for Research Software** (Netherlands eScience Center) — Enmarca la exigencia de repositorio público, licencia y `CITATION.cff`.
- **The Turing Way** ([the-turing-way.netlify.app](https://the-turing-way.netlify.app)) — Guía comunitaria de ciencia reproducible y abierta; se recomiendan sus capítulos sobre *Research Data Management* y *Reproducible Environments*.
- **Licenciamiento OSI** ([opensource.org](https://opensource.org/licenses)) — Página oficial de la Open Source Initiative para elegir entre MIT y Apache 2.0 y entender sus implicaciones.
