"""
Regresión Lineal Simple
Dataset: Diabetes (scikit-learn)
Variable: BMI → progresión de la enfermedad
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from utils import metricas_regresion, guardar_informe, grafico_real_vs_predicho, REPORTES_DIR, timestamp


def regresion_lineal_simple():
    print("=" * 50)
    print("  REGRESIÓN LINEAL SIMPLE – Dataset: Diabetes")
    print("=" * 50)

    # Carga y preparación
    datos = load_diabetes()
    # Usar solo la variable BMI (índice 2) como predictor
    X = datos.data[:, 2].reshape(-1, 1)
    y = datos.target

    print(f"\n  Muestras totales : {len(y)}")
    print(f"  Variable X       : BMI (normalizado)")
    print(f"  Variable y       : Progresión de enfermedad (valor cuantitativo)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Entrenamiento
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    print(f"\n  Coeficiente (pendiente) : {modelo.coef_[0]:.4f}")
    print(f"  Intercepto             : {modelo.intercept_:.4f}")

    info_metricas = metricas_regresion(y_test, y_pred, "Regresión Lineal Simple – Diabetes")

    # Gráfico
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X_test, y_test, alpha=0.6, color="steelblue", label="Datos reales")
    x_line = np.linspace(X_test.min(), X_test.max(), 200).reshape(-1, 1)
    ax.plot(x_line, modelo.predict(x_line), color="red", lw=2, label="Recta de regresión")
    ax.set_xlabel("BMI (normalizado)")
    ax.set_ylabel("Progresión de la enfermedad")
    ax.set_title("Regresión Lineal Simple – Diabetes")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    nombre_grafico = f"{REPORTES_DIR}/reg_lineal_simple_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    grafico_real_vs_predicho(y_test, y_pred, "Reg_Lineal_Simple_Diabetes")

    # Informe
    informe = (
        "REGRESIÓN LINEAL SIMPLE – Dataset: Diabetes\n"
        "=" * 50 + "\n"
        f"Descripción: Predice la progresión de diabetes usando solo la variable BMI.\n"
        f"Tamaño del dataset: {len(y)} muestras\n"
        f"Train/Test split: 80% / 20%\n\n"
        f"Coeficiente (pendiente): {modelo.coef_[0]:.4f}\n"
        f"Intercepto: {modelo.intercept_:.4f}\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  Un R² > 0.3 indica correlación moderada; la regresión lineal simple\n"
        "  con una sola variable es una primera aproximación. Se esperan residuos\n"
        "  dispersos ya que la diabetes depende de múltiples factores.\n"
    )
    guardar_informe("reg_lineal_simple", informe)
