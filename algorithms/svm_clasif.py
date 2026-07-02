"""
SVM – Clasificación
Dataset: Digits (scikit-learn)
Clasificación de dígitos escritos a mano (0-9)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from utils import metricas_clasificacion, guardar_informe, grafico_confusion


def svm_clasificacion():
    print("=" * 50)
    print("  SVM CLASIFICACIÓN – Dataset: Digits")
    print("=" * 50)

    datos = load_digits()
    X, y = datos.data, datos.target
    clases = [str(i) for i in datos.target_names]

    print(f"\n  Muestras: {len(y)} | Variables (píxeles): {X.shape[1]}")
    print(f"  Clases: dígitos 0-9")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    modelo = SVC(kernel="rbf", C=10, gamma="scale", random_state=42, probability=True)
    modelo.fit(X_train_s, y_train)
    y_pred = modelo.predict(X_test_s)

    info_metricas = metricas_clasificacion(y_test, y_pred, clases, "SVM – Digits")

    grafico_confusion(y_test, y_pred, clases, "SVM_Digits")

    # Visualización: algunos ejemplos con su predicción
    fig, axes = plt.subplots(3, 6, figsize=(12, 6))
    for ax, idx in zip(axes.flat, range(18)):
        ax.imshow(X_test[idx].reshape(8, 8), cmap="gray_r", interpolation="nearest")
        real = y_test[idx]
        pred = y_pred[idx]
        color = "green" if real == pred else "red"
        ax.set_title(f"R:{real} P:{pred}", color=color, fontsize=8)
        ax.axis("off")

    fig.suptitle("SVM Digits – Ejemplos de clasificación\n(verde=correcto, rojo=error)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/svm_clasif_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    from sklearn.metrics import accuracy_score
    informe = (
        "SVM CLASIFICACIÓN – Dataset: Digits\n"
        "=" * 50 + "\n"
        f"Muestras: {len(y)} | Píxeles: {X.shape[1]}\n"
        f"Kernel: RBF | C=10 | gamma=scale\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  El SVM con kernel RBF proyecta los datos a un espacio de alta dimensión\n"
        "  donde los dígitos son linealmente separables. Sobre Digits alcanza\n"
        "  accuracy > 98%, siendo uno de los mejores clasificadores clásicos.\n"
    )
    guardar_informe("svm_clasif", informe)
