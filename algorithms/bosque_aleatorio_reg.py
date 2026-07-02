"""
Bosque Aleatorio – Regresión
Dataset: Air Quality (OpenML id=41483)
Predicción de concentración de CO (GT)
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml
from utils import metricas_regresion, guardar_informe, grafico_real_vs_predicho


def bosque_aleatorio_regresion():
    print("=" * 50)
    print("  BOSQUE ALEATORIO (REGR.) – Dataset: Air Quality")
    print("=" * 50)

    print("\n  Cargando dataset Air Quality desde OpenML...")
    datos = fetch_openml(data_id=41483, as_frame=True, parser="auto")
    df = datos.frame.copy()

    target_col = datos.target_names[0]
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df.dropna(inplace=True)

    # Filtrar valores centinela negativos
    df = df[df[target_col] > 0]

    X = df.drop(columns=datos.target_names)
    X = X.select_dtypes(include="number")
    # Eliminar columnas con demasiados nulos
    X = X.dropna(axis=1, thresh=int(0.8 * len(X)))
    X = X.fillna(X.median(numeric_only=True))
    y = df[target_col].astype(float)

    print(f"  Muestras: {len(y)} | Variables: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    modelo = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    info_metricas = metricas_regresion(y_test.values, y_pred, "Bosque Aleatorio – Air Quality")

    importancias = pd.Series(modelo.feature_importances_, index=X.columns)
    importancias = importancias.sort_values(ascending=False).head(10)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    importancias.plot(kind="barh", ax=axes[0], color="forestgreen")
    axes[0].invert_yaxis()
    axes[0].set_title("Top 10 – Importancia de variables")
    axes[0].set_xlabel("Importancia")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_test, y_pred, alpha=0.35, color="steelblue", edgecolors="k", linewidths=0.2)
    lim = [float(y_test.min()), float(y_test.max())]
    axes[1].plot(lim, lim, "r--", lw=2, label="Perfecta predicción")
    axes[1].set_xlabel("Real")
    axes[1].set_ylabel("Predicho")
    axes[1].set_title("Real vs Predicho")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Bosque Aleatorio Regresión – Air Quality", fontsize=13, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/bosque_aleatorio_reg_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    informe = (
        "BOSQUE ALEATORIO (REGRESIÓN) – Dataset: Air Quality\n"
        "=" * 50 + "\n"
        f"Muestras: {len(y)} | Variables: {X.shape[1]}\n"
        "Hiperparámetros: n_estimators=100, max_depth=10\n\n"
        "Top 10 variables por importancia:\n"
        + importancias.to_string()
        + "\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  El bosque aleatorio promedia múltiples árboles reduciendo la varianza.\n"
        "  Las lecturas de sensores de otros gases (NOx, NO2) suelen correlacionar\n"
        "  fuertemente con la concentración de CO.\n"
    )
    guardar_informe("bosque_aleatorio_reg", informe)
