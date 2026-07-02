"""
Árbol de Decisión – Regresión
Dataset: Bike Sharing (OpenML id=42712)
Predicción de cantidad de alquileres de bicicletas
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml
import pandas as pd
from utils import metricas_regresion, guardar_informe, grafico_real_vs_predicho


def arbol_decision_regresion():
    print("=" * 50)
    print("  ÁRBOL DE DECISIÓN (REGR.) – Dataset: Bike Sharing")
    print("=" * 50)

    print("\n  Cargando dataset Bike Sharing desde OpenML...")
    datos = fetch_openml(data_id=42712, as_frame=True, parser="auto")
    df = datos.frame.copy()

    target_col = datos.target_names[0] if datos.target_names else "cnt"
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df.dropna(inplace=True)

    X = df.drop(columns=datos.target_names)
    X = X.select_dtypes(include="number")
    y = df[target_col].astype(float)

    print(f"  Muestras: {len(y)} | Variables: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Comparar profundidades
    profundidades = [3, 5, 8, None]
    resultados = {}
    from sklearn.metrics import r2_score, mean_squared_error

    for p in profundidades:
        modelo = DecisionTreeRegressor(max_depth=p, random_state=42)
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        resultados[str(p)] = {
            "modelo": modelo,
            "pred": y_pred,
            "r2": r2_score(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        }

    print("\n  Comparación de profundidades:")
    print(f"  {'max_depth':^12} {'R²':^10} {'RMSE':^10}")
    print("  " + "-" * 34)
    for p, r in resultados.items():
        print(f"  {p:^12} {r['r2']:^10.4f} {r['rmse']:^10.4f}")

    mejor_p = max(resultados, key=lambda k: resultados[k]["r2"])
    print(f"\n  Mejor profundidad: {mejor_p}")
    info_metricas = metricas_regresion(
        y_test.values, resultados[mejor_p]["pred"],
        f"Árbol Decisión depth={mejor_p} – Bike Sharing"
    )

    # Importancia de características
    modelo_mejor = resultados[mejor_p]["modelo"]
    importancias = pd.Series(modelo_mejor.feature_importances_, index=X.columns)
    importancias = importancias.sort_values(ascending=False).head(10)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    importancias.plot(kind="barh", ax=axes[0], color="steelblue")
    axes[0].invert_yaxis()
    axes[0].set_title(f"Importancia de variables\n(depth={mejor_p})")
    axes[0].set_xlabel("Importancia")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_test, resultados[mejor_p]["pred"], alpha=0.4, color="coral",
                    edgecolors="k", linewidths=0.2)
    lim = [y_test.min(), y_test.max()]
    axes[1].plot(lim, lim, "r--", lw=2)
    axes[1].set_xlabel("Real")
    axes[1].set_ylabel("Predicho")
    axes[1].set_title("Real vs Predicho")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Árbol de Decisión Regresión – Bike Sharing", fontsize=13, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/arbol_decision_reg_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    tabla = "\n".join(
        f"  max_depth={p}: R²={r['r2']:.4f}  RMSE={r['rmse']:.4f}"
        for p, r in resultados.items()
    )
    informe = (
        "ÁRBOL DE DECISIÓN (REGRESIÓN) – Dataset: Bike Sharing\n"
        "=" * 50 + "\n"
        f"Muestras: {len(y)} | Variables: {X.shape[1]}\n\n"
        "Comparación de profundidades:\n" + tabla + "\n\n"
        f"Mejor profundidad: {mejor_p}\n\n"
        "Top variables por importancia:\n"
        + importancias.to_string()
        + "\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  Los árboles de decisión son interpretables y muestran qué variables\n"
        "  son más determinantes. La hora del día y la temperatura suelen ser\n"
        "  los factores principales en demanda de bicicletas.\n"
    )
    guardar_informe("arbol_decision_reg", informe)
