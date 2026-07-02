"""
K-Vecinos más Cercanos (KNN) – Clasificación
Dataset: Wine (scikit-learn)
Clasificación de tipo de vino (1, 2, 3)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from utils import metricas_clasificacion, guardar_informe, grafico_confusion


def knn_clasificacion():
    print("=" * 50)
    print("  KNN – Dataset: Wine")
    print("=" * 50)

    datos = load_wine()
    X, y = datos.data, datos.target
    clases = datos.target_names

    print(f"\n  Muestras: {len(y)} | Variables: {X.shape[1]}")
    print(f"  Clases: {list(clases)}")
    print(f"  Distribución: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Búsqueda del mejor K
    k_vals = range(1, 21)
    scores = [
        cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train_s, y_train, cv=5).mean()
        for k in k_vals
    ]
    mejor_k = k_vals[np.argmax(scores)]
    print(f"\n  Mejor K (validación cruzada 5-fold): {mejor_k}")

    modelo = KNeighborsClassifier(n_neighbors=mejor_k)
    modelo.fit(X_train_s, y_train)
    y_pred = modelo.predict(X_test_s)

    info_metricas = metricas_clasificacion(y_test, y_pred, list(clases), f"KNN k={mejor_k} – Wine")

    grafico_confusion(y_test, y_pred, list(clases), "KNN_Wine")

    # Curva de accuracy vs K + frontera de decisión en 2D (PCA)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(k_vals, scores, marker="o", color="steelblue")
    axes[0].axvline(mejor_k, color="red", linestyle="--", label=f"K óptimo = {mejor_k}")
    axes[0].set_xlabel("Número de vecinos K")
    axes[0].set_ylabel("Accuracy (CV 5-fold)")
    axes[0].set_title("Selección de K óptimo")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Frontera de decisión en 2D
    pca = PCA(n_components=2)
    X_train_2d = pca.fit_transform(X_train_s)
    X_test_2d = pca.transform(X_test_s)

    modelo_2d = KNeighborsClassifier(n_neighbors=mejor_k)
    modelo_2d.fit(X_train_2d, y_train)

    h = 0.05
    x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
    y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = modelo_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    axes[1].contourf(xx, yy, Z, alpha=0.3, cmap="Set1")
    scatter = axes[1].scatter(X_test_2d[:, 0], X_test_2d[:, 1], c=y_test,
                               cmap="Set1", edgecolors="k", linewidths=0.5, s=60)
    axes[1].set_title(f"Frontera de decisión KNN (K={mejor_k}, PCA 2D)")
    axes[1].set_xlabel("Componente Principal 1")
    axes[1].set_ylabel("Componente Principal 2")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("KNN Clasificación – Wine", fontsize=13, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/knn_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    informe = (
        "KNN CLASIFICACIÓN – Dataset: Wine\n"
        "=" * 50 + "\n"
        f"Muestras: {len(y)} | Variables: {X.shape[1]}\n"
        f"Clases: {list(clases)}\n"
        f"Mejor K: {mejor_k} (validación cruzada 5-fold)\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  KNN clasifica asignando la clase mayoritaria entre los K vecinos más\n"
        "  cercanos. El Wine dataset contiene variables químicas del vino que\n"
        "  permiten distinguir bien las tres variedades con K pequeño.\n"
    )
    guardar_informe("knn", informe)
