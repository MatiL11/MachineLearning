"""
Trabajo Práctico Integrador – Machine Learning
Universidad Abierta Interamericana
Programación en Python – 2026
"""

import sys
from algorithms import (
    regresion_lineal_simple,
    regresion_lineal_multiple,
    regresion_polinomial,
    svr_regresion,
    arbol_decision_regresion,
    bosque_aleatorio_regresion,
    regresion_logistica,
    knn_clasificacion,
    svm_clasificacion,
    naive_bayes,
    arbol_decision_clasificacion,
    bosque_aleatorio_clasificacion,
)

MENU = """
╔══════════════════════════════════════════════════════╗
║         TRABAJO PRÁCTICO – MACHINE LEARNING          ║
╠══════════════════════════════════════════════════════╣
║  REGRESIÓN                                           ║
║   1.  Regresión Lineal Simple     (Diabetes)         ║
║   2.  Regresión Lineal Múltiple   (Wine Quality)     ║
║   3.  Regresión Polinomial        (California H.)    ║
║   4.  SVR – Soporte Vectorial     (Energy Effic.)    ║
║   5.  Árbol de Decisión Regr.     (Bike Sharing)     ║
║   6.  Bosque Aleatorio Regr.      (Air Quality)      ║
╠══════════════════════════════════════════════════════╣
║  CLASIFICACIÓN                                       ║
║   7.  Regresión Logística         (Breast Cancer)    ║
║   8.  K-Vecinos más Cercanos      (Wine)             ║
║   9.  SVM Clasificación           (Digits)           ║
║  10.  Naive Bayes                 (20 Newsgroups)    ║
║  11.  Árbol de Decisión Clasif.   (Iris)             ║
║  12.  Bosque Aleatorio Clasif.    (Breast Cancer)    ║
╠══════════════════════════════════════════════════════╣
║   0.  Salir                                          ║
╚══════════════════════════════════════════════════════╝
"""

OPCIONES = {
    1: regresion_lineal_simple,
    2: regresion_lineal_multiple,
    3: regresion_polinomial,
    4: svr_regresion,
    5: arbol_decision_regresion,
    6: bosque_aleatorio_regresion,
    7: regresion_logistica,
    8: knn_clasificacion,
    9: svm_clasificacion,
    10: naive_bayes,
    11: arbol_decision_clasificacion,
    12: bosque_aleatorio_clasificacion,
}


def main():
    while True:
        print(MENU)
        try:
            opcion = int(input("Seleccione una opción: ").strip())
        except (ValueError, EOFError):
            print("Entrada inválida. Ingrese un número del 0 al 12.")
            continue

        if opcion == 0:
            print("Saliendo del programa. ¡Hasta luego!")
            sys.exit(0)
        elif opcion in OPCIONES:
            print()
            OPCIONES[opcion]()
            input("\nPresione Enter para volver al menú...")
        else:
            print("Opción no válida. Ingrese un número del 0 al 12.")


if __name__ == "__main__":
    main()
