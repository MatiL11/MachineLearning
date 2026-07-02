"""
Bosque Aleatorio – Clasificación
Dataset: Breast Cancer (scikit-learn)
Clasificación: maligno / benigno
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from utils import metricas_clasificacion, guardar_informe, grafico_confusion


def bosque_aleatorio_clasificacion():
    print("=" * 50)
    print("  BOSQUE ALEATORIO (CLASIF.) – Dataset: Breast Cancer")
    print("=" * 50)

    datos = load_breast_cancer()
    X, y = datos.data, datos.target
    clases = datos.target_names

    print(f"\n  Muestras: {len(y)} | Variables: {X.shape[1]}")
    print(f"  Clases: {list(clases)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    modelo = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]

    info_metricas = metricas_clasificacion(
        y_test, y_pred, list(clases), "Bosque Aleatorio – Breast Cancer"
    )

    grafico_confusion(y_test, y_pred, list(clases), "BosqueAleatorio_BreastCancer")

    # Importancia de variables
    importancias = pd.Series(modelo.feature_importances_, index=datos.feature_names)
    importancias = importancias.sort_values(ascending=False).head(15)

    # Curva ROC
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    importancias.plot(kind="barh", ax=axes[0], color="forestgreen")
    axes[0].invert_yaxis()
    axes[0].set_title("Top 15 – Importancia de variables")
    axes[0].set_xlabel("Importancia (Gini)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(fpr, tpr, lw=2, color="darkorange", label=f"AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--")
    axes[1].set_xlabel("Tasa falsos positivos")
    axes[1].set_ylabel("Tasa verdaderos positivos")
    axes[1].set_title("Curva ROC")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Bosque Aleatorio Clasificación – Breast Cancer", fontsize=13, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/bosque_aleatorio_clasif_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    informe = (
        "BOSQUE ALEATORIO (CLASIFICACIÓN) – Dataset: Breast Cancer\n"
        "=" * 50 + "\n"
        f"Muestras: {len(y)} | Variables: {X.shape[1]}\n"
        f"Clases: {list(clases)}\n"
        f"Hiperparámetros: n_estimators=200, max_depth=None\n"
        f"AUC-ROC: {roc_auc:.4f}\n\n"
        "Top variables por importancia:\n"
        + importancias.to_string()
        + "\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  El bosque aleatorio es robusto al sobreajuste y provee importancias\n"
        "  de variables confiables. Sobre Breast Cancer supera al árbol simple\n"
        "  gracias al promedio de 200 árboles con subconjuntos de variables.\n"
    )
    guardar_informe("bosque_aleatorio_clasif", informe)
