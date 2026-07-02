"""
Naive Bayes
Dataset: 20 Newsgroups (texto) – scikit-learn
Clasificación de noticias en 6 categorías
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from utils import metricas_clasificacion, guardar_informe, grafico_confusion


CATEGORIAS = [
    "rec.sport.baseball",
    "rec.sport.hockey",
    "sci.med",
    "sci.space",
    "talk.politics.guns",
    "talk.religion.misc",
]

NOMBRES_CORTOS = ["baseball", "hockey", "medicina", "espacio", "política", "religión"]


def naive_bayes():
    print("=" * 50)
    print("  NAIVE BAYES – Dataset: 20 Newsgroups (texto)")
    print("=" * 50)

    print(f"\n  Categorías: {NOMBRES_CORTOS}")
    print("  Cargando datos...")

    train_data = fetch_20newsgroups(subset="train", categories=CATEGORIAS, remove=("headers", "footers", "quotes"))
    test_data = fetch_20newsgroups(subset="test", categories=CATEGORIAS, remove=("headers", "footers", "quotes"))

    X_train, y_train = train_data.data, train_data.target
    X_test, y_test = test_data.data, test_data.target

    print(f"  Train: {len(y_train)} | Test: {len(y_test)}")

    pipeline = make_pipeline(
        TfidfVectorizer(max_features=20_000, sublinear_tf=True, stop_words="english"),
        MultinomialNB(alpha=0.1),
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    info_metricas = metricas_clasificacion(y_test, y_pred, NOMBRES_CORTOS, "Naive Bayes – 20 Newsgroups")

    grafico_confusion(y_test, y_pred, NOMBRES_CORTOS, "NaiveBayes_Newsgroups")

    # Top palabras por categoría
    tfidf = pipeline.named_steps["tfidfvectorizer"]
    nb = pipeline.named_steps["multinomialnb"]
    vocab = np.array(tfidf.get_feature_names_out())

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, i, cat in zip(axes.flat, range(len(CATEGORIAS)), NOMBRES_CORTOS):
        top_idx = nb.feature_log_prob_[i].argsort()[-15:][::-1]
        palabras = vocab[top_idx]
        pesos = nb.feature_log_prob_[i][top_idx]
        ax.barh(palabras[::-1], pesos[::-1], color="steelblue")
        ax.set_title(f"Top palabras: {cat}", fontsize=9)
        ax.set_xlabel("log P(palabra|clase)", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Naive Bayes – Palabras más representativas por categoría",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    from utils import REPORTES_DIR, timestamp
    nombre_grafico = f"{REPORTES_DIR}/naive_bayes_{timestamp()}.png"
    plt.savefig(nombre_grafico, dpi=120, bbox_inches="tight")
    print(f"  Gráfico guardado en: {nombre_grafico}")
    plt.show()

    informe = (
        "NAIVE BAYES – Dataset: 20 Newsgroups\n"
        "=" * 50 + "\n"
        f"Categorías: {CATEGORIAS}\n"
        f"Train: {len(y_train)} | Test: {len(y_test)}\n"
        "Pipeline: TF-IDF (20.000 features) + MultinomialNB (alpha=0.1)\n\n"
        + info_metricas
        + "\nInterpretación:\n"
        "  Naive Bayes asume independencia entre palabras (bag of words).\n"
        "  Con TF-IDF logra resultados competitivos en clasificación de texto\n"
        "  siendo muy rápido de entrenar incluso con vocabularios grandes.\n"
    )
    guardar_informe("naive_bayes", informe)
