"""
Regresión Logística
Dataset: Breast Cancer (scikit-learn)
Clasificación: maligno / benigno
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from utils import metricas_clasificacion, guardar_informe, grafico_confusion


def reg_logistica():
    print("=" * 50)
    print("  REGRESIÓN LOGÍSTICA – Dataset: Breast Cancer")
    print("=" * 50)

    datos = load_breast_cancer()
    X, y = datos.data, datos.target
    clases = datos.target_names

    print(f"\n  Muestras: {len(y)} | Variables: {X.shape[1]}")
    print(f"  Clases: {list(clases)}  (0={clases[0]}, 1={clases[1]})")
    print(f"  Distribución: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    modelo = LogisticRegression(max_iter=1000, random_state=42)
    modelo.fit(X_train_s, y_train)
    y_pred = modelo.predict(X_test_s)
    y_proba = modelo.predict_proba(X_test_s)[:, 1]

    info_metricas = metricas_clasificacion(y_test, y_pred, list(clases), "Reg. Logística – Breast Cancer")

    grafico_confusion(y_test, y_pred, list(clases), "Reg_Logistica_BreastCancer")

    # Curva ROC
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, lw=2, color="darkorange", label=f"AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_xlabel("Tasa falsos positivos")
    axes[0].set_ylabel("Tasa verdaderos positivos")
    axes[0].set_title("Curva ROC – Regresión Logística")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Top coeficientes
    coef = np.abs(modelo.coef_[0])
    top_idx = coef.argsort()[-10:][::-1]
    top_nombres = [datos.feature_names[i] for i in top_idx]
    top_vals = [modelo.coef_[0][i] for i in top_idx]
    colores = ["crimson" if v < 0 else "steelblue" for v in top_vals]
    axes[1].barh(top_nombres[::-1], top_vals[::-1], color=colores[::-1])
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_title("Top 10 coeficientes")
    axes[1].set_xlabel("Coeficiente")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Regresión Logística – Breast Cancer", fontsize=13, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/reg_logistica_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    from sklearn.metrics import accuracy_score
    informe = (
        "REGRESIÓN LOGÍSTICA – Dataset: Breast Cancer\n"
        "=" * 50 + "\n"
        f"Muestras: {len(y)} | Variables: {X.shape[1]}\n"
        f"Clases: {list(clases)}\n"
        f"AUC-ROC: {roc_auc:.4f}\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  La regresión logística produce probabilidades directas de malignidad.\n"
        "  Un AUC cercano a 1 indica excelente discriminación entre clases.\n"
        "  Variables como 'worst radius' y 'worst perimeter' suelen ser las\n"
        "  más predictivas de malignidad.\n"
    )
    guardar_informe("reg_logistica", informe)


regresion_logistica = reg_logistica
