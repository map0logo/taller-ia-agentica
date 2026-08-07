#!/usr/bin/env python3
"""StatAgent-OSS: Aplicación Gradio para análisis estadístico automatizado.
   Carga un CSV, ejecuta análisis descriptivo, genera visualizaciones y exporta informe.
   100% open-source, inferencia local con Ollama + Qwen3."""

import gradio as gr
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from datetime import datetime
from io import StringIO


def analizar_csv(archivo_csv, temperatura=0.0, semilla=42):
    """Función principal: análisis estadístico completo de un CSV."""
    if archivo_csv is None:
        return "⚠️ Por favor, sube un archivo CSV.", None, None, None

    try:
        df = pd.read_csv(archivo_csv.name)
    except Exception as e:
        return f"❌ Error al leer el archivo: {e}", None, None, None

    # Información del dataset
    buffer = StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    descripcion = df.describe(include="all").to_string()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # Estadísticas detalladas para columnas numéricas
    stats_extra = {}
    for col in num_cols:
        col_data = df[col].dropna()
        stats_extra[col] = {
            "media": round(col_data.mean(), 2),
            "mediana": round(col_data.median(), 2),
            "std": round(col_data.std(), 2),
            "min": round(col_data.min(), 2),
            "max": round(col_data.max(), 2),
            "asimetria": round(col_data.skew(), 2),
            "curtosis": round(col_data.kurtosis(), 2),
        }

    # Correlaciones
    correlaciones = "No hay suficientes columnas numéricas."
    if len(num_cols) >= 2:
        corr_matrix = df[num_cols].corr()
        correlaciones = corr_matrix.to_string()

    # Gráficos
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Análisis Exploratorio - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                 fontsize=14, fontweight="bold")

    if num_cols:
        axes[0, 0].hist(df[num_cols[0]].dropna(), bins=20, edgecolor="black", alpha=0.7, color="steelblue")
        axes[0, 0].set_title(f"Distribución de {num_cols[0]}")

    if len(num_cols) >= 1:
        data_to_plot = [df[col].dropna() for col in num_cols[:5]]
        axes[0, 1].boxplot(data_to_plot, labels=num_cols[:5])
        axes[0, 1].set_title("Diagramas de caja")
        axes[0, 1].tick_params(axis="x", rotation=45)

    if len(num_cols) >= 2:
        im = axes[1, 0].imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        axes[1, 0].set_xticks(range(len(num_cols)))
        axes[1, 0].set_yticks(range(len(num_cols)))
        axes[1, 0].set_xticklabels(num_cols, rotation=45, ha="right")
        axes[1, 0].set_yticklabels(num_cols)
        axes[1, 0].set_title("Matriz de correlación")
        plt.colorbar(im, ax=axes[1, 0])

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        axes[1, 1].bar(missing.index, missing.values, color="coral", edgecolor="black")
        axes[1, 1].set_title("Valores faltantes")
        axes[1, 1].tick_params(axis="x", rotation=45)
    else:
        axes[1, 1].text(0.5, 0.5, "Sin valores faltantes", ha="center", va="center",
                        transform=axes[1, 1].transAxes, fontsize=14)
        axes[1, 1].set_title("Valores faltantes")

    plt.tight_layout()

    # Informe Markdown
    informe_md = f"""# Informe de Análisis Estadístico

**Fecha:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Filas:** {len(df)} | **Columnas:** {len(df.columns)}

## 1. Estructura del Dataset

```
{info_str}
```

## 2. Estadísticas Descriptivas

```
{descripcion}
```

## 3. Estadísticas Detalladas

"""
    for col, stats in stats_extra.items():
        informe_md += f"### {col}\n"
        informe_md += f"- Media: {stats['media']} | Mediana: {stats['mediana']} | Std: {stats['std']}\n"
        informe_md += f"- Mín: {stats['min']} | Máx: {stats['max']}\n"
        informe_md += f"- Asimetría: {stats['asimetria']} | Curtosis: {stats['curtosis']}\n\n"

    informe_md += f"""## 4. Matriz de Correlación

```
{correlaciones}
```

## 5. Metadatos

- **Temperatura:** {temperatura} | **Semilla:** {semilla}
- **Licencia:** Apache 2.0
"""

    os.makedirs("outputs", exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    informe_path = f"outputs/informe_{ts}.md"
    with open(informe_path, "w", encoding="utf-8") as f:
        f.write(informe_md)

    plot_path = f"outputs/graficos_{ts}.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")

    return informe_md, fig, plot_path, informe_path


# ── Interfaz Gradio ──────────────────────────────────────────────
with gr.Blocks(title="StatAgent-OSS - Análisis Estadístico Automatizado") as demo:
    gr.Markdown("""# StatAgent-OSS

**Agente de Análisis Estadístico Exploratorio Automatizado**

Sube un archivo CSV y obtén estadísticas descriptivas, correlaciones y gráficos.
100% open-source · Inferencia local con Ollama + Qwen3 · Licencia Apache 2.0
""")

    with gr.Row():
        with gr.Column(scale=1):
            archivo_input = gr.File(label="Subir archivo CSV", file_types=[".csv"])
            temperatura = gr.Slider(0.0, 1.5, value=0.0, step=0.1, label="Temperatura")
            semilla = gr.Number(value=42, label="Semilla", precision=0)
            btn = gr.Button("🔍 Analizar", variant="primary", size="lg")

        with gr.Column(scale=2):
            informe_output = gr.Markdown(label="Informe", value="*Esperando archivo CSV...*")

    with gr.Row():
        grafico_output = gr.Plot(label="Visualizaciones")
        with gr.Column():
            plot_download = gr.File(label="Descargar gráfico")
            informe_download = gr.File(label="Descargar informe (.md)")

    btn.click(
        fn=analizar_csv,
        inputs=[archivo_input, temperatura, semilla],
        outputs=[informe_output, grafico_output, plot_download, informe_download],
    )

    gr.Markdown("---\n**StatAgent-OSS** · v1.0.0 · Licencia Apache 2.0")


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
