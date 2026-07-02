"""
SVR – Support Vector Regression
Dataset: Energy Efficiency (OpenML id=573)
Predicción de carga de calefacción (Heating Load)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml
from utils import metricas_regresion, guardar_informe, grafico_real_vs_predicho


def svr_regresion():
    print("=" * 50)
    print("  SVR (REGRESIÓN) – Dataset: Energy Efficiency")
    print("=" * 50)

    print("\n  Cargando dataset Energy Efficiency desde OpenML...")
    datos = fetch_openml(data_id=573, as_frame=True, parser="auto")
    df = datos.frame.copy()

    # La primera columna de target es Heating Load (Y1)
    target_col = datos.target_names[0]
    import pandas as pd
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df.dropna(inplace=True)

    X = df.drop(columns=datos.target_names)
    X = X.select_dtypes(include="number")
    y = df[target_col].astype(float)

    print(f"  Muestras: {len(y)} | Variables: {X.shape[1]}")
    print(f"  Target: {target_col} (carga de calefacción)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_test_s = scaler_X.transform(X_test)
    y_train_s = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    # Comparar kernels
    kernels = ["linear", "rbf", "poly"]
    resultados = {}
    from sklearn.metrics import r2_score, mean_squared_error

    for k in kernels:
        modelo = SVR(kernel=k, C=10, epsilon=0.1)
        modelo.fit(X_train_s, y_train_s)
        y_pred_s = modelo.predict(X_test_s)
        y_pred = scaler_y.inverse_transform(y_pred_s.reshape(-1, 1)).ravel()
        resultados[k] = {
            "pred": y_pred,
            "r2": r2_score(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        }

    print("\n  Comparación de kernels SVR:")
    print(f"  {'Kernel':^10} {'R²':^10} {'RMSE':^10}")
    print("  " + "-" * 32)
    for k, r in resultados.items():
        print(f"  {k:^10} {r['r2']:^10.4f} {r['rmse']:^10.4f}")

    mejor_kernel = max(resultados, key=lambda k: resultados[k]["r2"])
    print(f"\n  Mejor kernel: {mejor_kernel}")

    info_metricas = metricas_regresion(
        y_test.values, resultados[mejor_kernel]["pred"],
        f"SVR kernel={mejor_kernel} – Energy Efficiency"
    )

    # Gráfico comparativo
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (k, r) in zip(axes, resultados.items()):
        ax.scatter(y_test, r["pred"], alpha=0.5, color="steelblue", edgecolors="k", linewidths=0.3)
        lim = [min(y_test.min(), r["pred"].min()), max(y_test.max(), r["pred"].max())]
        ax.plot(lim, lim, "r--", lw=2)
        ax.set_title(f"Kernel: {k}\nR²={r['r2']:.3f}")
        ax.set_xlabel("Real")
        ax.set_ylabel("Predicho")
        ax.grid(True, alpha=0.3)

    fig.suptitle("SVR – Energy Efficiency (Heating Load)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/svr_regresion_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    tabla = "\n".join(
        f"  Kernel {k}: R²={r['r2']:.4f}  RMSE={r['rmse']:.4f}"
        for k, r in resultados.items()
    )
    informe = (
        "SVR (REGRESIÓN) – Dataset: Energy Efficiency\n"
        "=" * 50 + "\n"
        f"Target: {target_col} | Muestras: {len(y)} | Variables: {X.shape[1]}\n\n"
        "Comparación de kernels (C=10, epsilon=0.1):\n" + tabla + "\n\n"
        f"Mejor kernel: {mejor_kernel}\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  El SVR con kernel RBF suele superar al lineal cuando la relación\n"
        "  entre variables no es lineal, como ocurre en datos de eficiencia\n"
        "  energética donde el diseño del edificio tiene efectos complejos.\n"
    )
    guardar_informe("svr_regresion", informe)
