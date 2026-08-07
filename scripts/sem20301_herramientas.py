#!/usr/bin/env python3
"""Herramientas para el agente analista: CSVReader, PythonREPL y PlotSaver.
Ejecutables localmente, sin dependencia de APIs externas."""

import pandas as pd
import numpy as np
import io
import sys
import traceback
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from typing import Dict, Any


class CSVReader:
    """Lee archivos CSV y devuelve estructura, tipos y estadísticas básicas."""

    @staticmethod
    def read_csv(path: str) -> Dict[str, Any]:
        try:
            df = pd.read_csv(path)
            preview = df.head(10).to_string()

            numeric_stats = {}
            for col in df.select_dtypes(include=[np.number]).columns:
                numeric_stats[col] = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "n_missing": int(df[col].isna().sum()),
                }

            return {
                "success": True,
                "path": path,
                "shape": {"rows": len(df), "columns": len(df.columns)},
                "columns": list(df.columns),
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                "preview": preview,
                "numeric_stats": numeric_stats,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


class PythonREPL:
    """Entorno de ejecución Python aislado para código generado por el agente."""

    def __init__(self):
        self.globals: Dict[str, Any] = {
            "pd": pd,
            "np": np,
            "plt": plt,
        }

    def execute(self, code: str, timeout: int = 30) -> Dict[str, Any]:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

        try:
            exec(code, self.globals)
            stdout = sys.stdout.getvalue()
            stderr = sys.stderr.getvalue()
            return {
                "success": True,
                "stdout": stdout.strip(),
                "stderr": stderr.strip(),
                "error": None,
            }
        except Exception as e:
            return {
                "success": False,
                "stdout": sys.stdout.getvalue().strip(),
                "stderr": sys.stderr.getvalue().strip(),
                "error": f"{type(e).__name__}: {str(e)}",
            }
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

    def add_variable(self, name: str, value: Any):
        self.globals[name] = value


class PlotSaver:
    """Guarda la figura actual de matplotlib en disco."""

    @staticmethod
    def save_figure(filename: str, dpi: int = 150) -> Dict[str, Any]:
        try:
            fig = plt.gcf()
            if fig.get_axes():
                os.makedirs("plots", exist_ok=True)
                filepath = os.path.join("plots", filename)
                fig.savefig(filepath, dpi=dpi, bbox_inches="tight")
                plt.close(fig)
                return {"success": True, "path": filepath}
            return {"success": False, "error": "No hay figura activa"}
        except Exception as e:
            return {"success": False, "error": str(e)}


if __name__ == "__main__":
    # Demo: generar un CSV temporal y probar las herramientas
    demo_csv = "/tmp/demo_tools.csv"
    pd.DataFrame(
        {
            "x": np.random.normal(10, 3, 50),
            "y": np.random.normal(20, 5, 50),
            "grupo": np.random.choice(["A", "B"], 50),
        }
    ).to_csv(demo_csv, index=False)

    reader = CSVReader()
    repl = PythonREPL()
    saver = PlotSaver()

    print("=== CSVReader ===")
    result = reader.read_csv(demo_csv)
    print(f"  Columnas: {result['columns']}")
    print(f"  Filas: {result['shape']['rows']}")
    print(f"  Numeric stats: {list(result.get('numeric_stats', {}).keys())}")

    print("\n=== PythonREPL ===")
    exec_result = repl.execute(
        "import pandas as pd\n"
        "df = pd.read_csv('/tmp/demo_tools.csv')\n"
        "print(f'Media de x: {df[\"x\"].mean():.2f}')\n"
        'print(f\'Correlación x-y: {df["x"].corr(df["y"]):.2f}\')'
    )
    print(f"  Success: {exec_result['success']}")
    print(f"  Output: {exec_result['stdout']}")

    print("\n=== PlotSaver ===")
    plt.figure()
    pd.read_csv(demo_csv).plot.scatter("x", "y")
    plot_result = saver.save_figure("demo_scatter.png")
    print(f"  {plot_result}")

    os.remove(demo_csv)
    import shutil

    #shutil.rmtree("plots", ignore_errors=True)
