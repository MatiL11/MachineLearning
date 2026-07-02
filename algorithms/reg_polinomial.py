"""
Regresión Polinomial
Dataset: California Housing (scikit-learn)
Variable seleccionada: MedInc (ingreso medio) → precio de vivienda
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from utils import metricas_regresion, guardar_informe, grafico_real_vs_predicho, REPORTES_DIR, timestamp


def regresion_polinomial():
    print("=" * 50)
    print("  REGRESIÓN POLINOMIAL – Dataset: California Housing")
    print("=" * 50)

    datos = fetch_california_housing()
    # Usar solo MedInc (ingreso medio del bloque) como predictor
    X = datos.data[:, 0].reshape(-1, 1)   # MedInc
    y = datos.target                        # precio en cientos de miles de dólares

    print(f"\n  Muestras: {len(y)}")
    print(f"  Variable X: MedInc (ingreso medio)")
    print(f"  Variable y: Precio de vivienda (×$100.000)")

    # Submuestreo para visualización más rápida
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y), 3000, replace=False)
    X, y = X[idx], y[idx]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    resultados = {}
    for grado in [1, 2, 3, 4]:
        modelo = make_pipeline(PolynomialFeatures(grado), LinearRegression())
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        from sklearn.metrics import r2_score, mean_squared_error
        resultados[grado] = {
            "modelo": modelo,
            "pred": y_pred,
            "r2": r2_score(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        }

    print("\n  Comparación de grados polinomiales:")
    print(f"  {'Grado':^8} {'R²':^10} {'RMSE':^10}")
    print("  " + "-" * 30)
    for g, r in resultados.items():
        print(f"  {g:^8} {r['r2']:^10.4f} {r['rmse']:^10.4f}")

    mejor_grado = max(resultados, key=lambda g: resultados[g]["r2"])
    print(f"\n  Mejor grado: {mejor_grado} (R²={resultados[mejor_grado]['r2']:.4f})")

    info_metricas = metricas_regresion(
        y_test, resultados[mejor_grado]["pred"],
        f"Regresión Polinomial Grado {mejor_grado} – California Housing"
    )

    # Gráfico
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    x_plot = np.linspace(X_test.min(), X_test.max(), 300).reshape(-1, 1)
    colores = ["steelblue", "darkorange", "green", "red"]

    for ax, (grado, res), color in zip(axes.flat, resultados.items(), colores):
        ax.scatter(X_test, y_test, alpha=0.25, color="gray", s=10, label="Datos")
        ax.plot(x_plot, res["modelo"].predict(x_plot), color=color, lw=2,
                label=f"Grado {grado}")
        ax.set_title(f"Grado {grado}  |  R²={res['r2']:.3f}")
        ax.set_xlabel("MedInc")
        ax.set_ylabel("Precio")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Regresión Polinomial – California Housing", fontsize=14, fontweight="bold")
    plt.tight_layout()
    nombre_grafico = f"{REPORTES_DIR}/reg_polinomial_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    grafico_real_vs_predicho(
        y_test, resultados[mejor_grado]["pred"],
        f"Reg_Polinomial_Grado{mejor_grado}_CaliforniaHousing"
    )

    tabla = "\n".join(
        f"  Grado {g}: R²={r['r2']:.4f}  RMSE={r['rmse']:.4f}"
        for g, r in resultados.items()
    )
    informe = (
        "REGRESIÓN POLINOMIAL – Dataset: California Housing\n"
        "=" * 50 + "\n"
        f"Variable X: MedInc | Variable y: Precio de vivienda\n"
        f"Muestras (submuestreo): {len(y)}\n\n"
        "Comparación de grados:\n" + tabla + "\n\n"
        f"Mejor grado: {mejor_grado}\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  El ajuste polinomial captura la relación no lineal entre ingreso\n"
        "  y precio. A mayor grado mayor ajuste al train, pero riesgo de\n"
        "  sobreajuste. El grado 2-3 suele ser el mejor trade-off.\n"
    )
    guardar_informe("reg_polinomial", informe)
