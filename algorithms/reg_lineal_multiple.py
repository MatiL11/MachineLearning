"""
Regresión Lineal Múltiple
Dataset: Wine Quality (OpenML id=40691)
Predicción de la puntuación de calidad del vino
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml
from utils import metricas_regresion, guardar_informe, grafico_real_vs_predicho


def regresion_lineal_multiple():
    print("=" * 50)
    print("  REGRESIÓN LINEAL MÚLTIPLE – Dataset: Wine Quality")
    print("=" * 50)

    print("\n  Cargando dataset Wine Quality desde OpenML...")
    datos = fetch_openml(data_id=40691, as_frame=True, parser="auto")
    df = datos.frame.copy()

    # La columna objetivo puede llamarse 'class' o 'quality'
    target_col = datos.target_names[0] if datos.target_names else "class"
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df.dropna(inplace=True)

    X = df.drop(columns=[target_col])
    # Mantener solo columnas numéricas
    X = X.select_dtypes(include="number")
    y = df[target_col].astype(float)

    print(f"  Muestras: {len(y)} | Variables predictoras: {X.shape[1]}")
    print(f"  Características: {list(X.columns)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    modelo = LinearRegression()
    modelo.fit(X_train_s, y_train)
    y_pred = modelo.predict(X_test_s)

    coef_df = pd.Series(modelo.coef_, index=X.columns).sort_values(key=abs, ascending=False)
    print("\n  Coeficientes (top 5 por magnitud):")
    print(coef_df.head(5).to_string())

    info_metricas = metricas_regresion(y_test, y_pred, "Reg. Lineal Múltiple – Wine Quality")

    # Gráfico de coeficientes
    fig, ax = plt.subplots(figsize=(9, 5))
    coef_df.plot(kind="barh", ax=ax, color=["crimson" if v < 0 else "steelblue" for v in coef_df])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Coeficientes – Regresión Lineal Múltiple (Wine Quality)")
    ax.set_xlabel("Coeficiente (estandarizado)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/reg_lineal_multiple_coef_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    grafico_real_vs_predicho(y_test.values, y_pred, "Reg_Lineal_Multiple_WineQuality")

    informe = (
        "REGRESIÓN LINEAL MÚLTIPLE – Dataset: Wine Quality\n"
        "=" * 50 + "\n"
        f"Muestras: {len(y)} | Variables: {X.shape[1]}\n"
        f"Variables: {list(X.columns)}\n\n"
        "Coeficientes (estandarizados):\n"
        + coef_df.to_string()
        + "\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  La regresión múltiple captura la contribución de cada variable química\n"
        "  en la puntuación de calidad. El alcohol y la acidez volátil suelen\n"
        "  ser los predictores más influyentes.\n"
    )
    guardar_informe("reg_lineal_multiple", informe)
