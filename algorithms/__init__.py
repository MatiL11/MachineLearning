from .reg_lineal_simple import regresion_lineal_simple
from .reg_lineal_multiple import regresion_lineal_multiple
from .reg_polinomial import regresion_polinomial
from .svr_regresion import svr_regresion
from .arbol_decision_reg import arbol_decision_regresion
from .bosque_aleatorio_reg import bosque_aleatorio_regresion
from .reg_logistica import regresion_logistica
from .knn import knn_clasificacion
from .svm_clasif import svm_clasificacion
from .naive_bayes import naive_bayes
from .arbol_decision_clasif import arbol_decision_clasificacion
from .bosque_aleatorio_clasif import bosque_aleatorio_clasificacion

__all__ = [
    "regresion_lineal_simple",
    "regresion_lineal_multiple",
    "regresion_polinomial",
    "svr_regresion",
    "arbol_decision_regresion",
    "bosque_aleatorio_regresion",
    "regresion_logistica",
    "knn_clasificacion",
    "svm_clasificacion",
    "naive_bayes",
    "arbol_decision_clasificacion",
    "bosque_aleatorio_clasificacion",
]
