"""Utilidades compartidas: guardar informe, mostrar métricas, graficar."""

import os
import datetime
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay,
)

REPORTES_DIR = "reportes"
os.makedirs(REPORTES_DIR, exist_ok=True)


def timestamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def guardar_informe(nombre_algoritmo: str, contenido: str) -> str:
    nombre = f"{REPORTES_DIR}/{nombre_algoritmo}_{timestamp()}.txt"
    with open(nombre, "w", encoding="utf-8") as f:
        f.write(contenido)
    print(f"  Informe guardado en: {nombre}")
    return nombre


def metricas_regresion(y_test, y_pred, nombre="") -> str:
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    linea = (
        f"\n{'='*45}\n"
        f"  Métricas de regresión  {nombre}\n"
        f"{'='*45}\n"
        f"  MSE  : {mse:.4f}\n"
        f"  RMSE : {rmse:.4f}\n"
        f"  MAE  : {mae:.4f}\n"
        f"  R²   : {r2:.4f}\n"
        f"{'='*45}\n"
    )
    print(linea)
    return linea


def metricas_clasificacion(y_test, y_pred, clases=None, nombre="") -> str:
    acc = accuracy_score(y_test, y_pred)
    reporte = classification_report(y_test, y_pred, target_names=clases)
    linea = (
        f"\n{'='*45}\n"
        f"  Métricas de clasificación  {nombre}\n"
        f"{'='*45}\n"
        f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)\n\n"
        f"{reporte}\n"
        f"{'='*45}\n"
    )
    print(linea)
    return linea


def grafico_real_vs_predicho(y_test, y_pred, titulo="Real vs Predicho", guardar=True):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_test, y_pred, alpha=0.4, color="steelblue", edgecolors="k", linewidths=0.3)
    lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lim, lim, "r--", lw=2, label="Perfecta predicción")
    axes[0].set_xlabel("Valor real")
    axes[0].set_ylabel("Valor predicho")
    axes[0].set_title("Real vs Predicho")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    residuos = y_test - y_pred
    axes[1].scatter(y_pred, residuos, alpha=0.4, color="coral", edgecolors="k", linewidths=0.3)
    axes[1].axhline(0, color="red", linestyle="--", lw=2)
    axes[1].set_xlabel("Valor predicho")
    axes[1].set_ylabel("Residuo")
    axes[1].set_title("Residuos")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(titulo, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if guardar:
        nombre_archivo = f"{REPORTES_DIR}/{titulo.replace(' ', '_')}_{timestamp()}.png"
        plt.savefig(nombre_archivo, dpi=120, bbox_inches="tight")
        print(f"  Gráfico guardado en: {nombre_archivo}")
    plt.show()


def grafico_confusion(y_test, y_pred, clases=None, titulo="Matriz de Confusión", guardar=True):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(titulo, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if guardar:
        nombre_archivo = f"{REPORTES_DIR}/{titulo.replace(' ', '_')}_{timestamp()}.png"
        plt.savefig(nombre_archivo, dpi=120, bbox_inches="tight")
        print(f"  Gráfico guardado en: {nombre_archivo}")
    plt.show()
