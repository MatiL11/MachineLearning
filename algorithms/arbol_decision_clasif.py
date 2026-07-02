"""
Árbol de Decisión – Clasificación
Dataset: Iris (scikit-learn)
Clasificación de especies de flor
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from utils import metricas_clasificacion, guardar_informe, grafico_confusion


def arbol_decision_clasificacion():
    print("=" * 50)
    print("  ÁRBOL DE DECISIÓN (CLASIF.) – Dataset: Iris")
    print("=" * 50)

    datos = load_iris()
    X, y = datos.data, datos.target
    clases = datos.target_names

    print(f"\n  Muestras: {len(y)} | Variables: {X.shape[1]}")
    print(f"  Clases: {list(clases)}")
    print(f"  Distribución: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Buscar profundidad óptima
    profundidades = range(1, 10)
    cv_scores = [
        cross_val_score(DecisionTreeClassifier(max_depth=p, random_state=42),
                        X_train, y_train, cv=5).mean()
        for p in profundidades
    ]
    mejor_p = list(profundidades)[np.argmax(cv_scores)]
    print(f"\n  Mejor profundidad (CV): {mejor_p}")

    modelo = DecisionTreeClassifier(max_depth=mejor_p, random_state=42)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    info_metricas = metricas_clasificacion(
        y_test, y_pred, list(clases), f"Árbol Decisión depth={mejor_p} – Iris"
    )

    grafico_confusion(y_test, y_pred, list(clases), "ArbolDecision_Iris")

    # Visualización del árbol
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    plot_tree(modelo, feature_names=datos.feature_names, class_names=list(clases),
              filled=True, rounded=True, fontsize=8, ax=axes[0])
    axes[0].set_title(f"Árbol de Decisión (profundidad={mejor_p})")

    # Curva de accuracy vs profundidad
    axes[1].plot(list(profundidades), cv_scores, marker="o", color="steelblue")
    axes[1].axvline(mejor_p, color="red", linestyle="--", label=f"Óptimo = {mejor_p}")
    axes[1].set_xlabel("Profundidad máxima")
    axes[1].set_ylabel("Accuracy (CV 5-fold)")
    axes[1].set_title("Selección de profundidad óptima")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Árbol de Decisión – Iris", fontsize=13, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/arbol_decision_clasif_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    # Importancia de características
    importancias = dict(zip(datos.feature_names, modelo.feature_importances_))
    print("\n  Importancia de variables:")
    for feat, imp in sorted(importancias.items(), key=lambda x: -x[1]):
        print(f"    {feat}: {imp:.4f}")

    informe = (
        "ÁRBOL DE DECISIÓN (CLASIFICACIÓN) – Dataset: Iris\n"
        "=" * 50 + "\n"
        f"Muestras: {len(y)} | Variables: {X.shape[1]}\n"
        f"Clases: {list(clases)}\n"
        f"Mejor profundidad: {mejor_p}\n\n"
        "Importancia de variables:\n"
        + "\n".join(f"  {k}: {v:.4f}" for k, v in sorted(importancias.items(), key=lambda x: -x[1]))
        + "\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  Los árboles de decisión son completamente interpretables. En Iris,\n"
        "  el largo y ancho del pétalo son las variables más discriminantes.\n"
        "  Con solo 2-3 niveles se logra separar perfectamente las especies.\n"
    )
    guardar_informe("arbol_decision_clasif", informe)
