
"""
Analyse de sentiment global et par aspect avec DistilBERT.
Prédiction des notes et comparaison par ablation.

Usage :
    python -m src.rating_model
"""

from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.aspects import split_sentences, split_aspect_segments


# =====================================================
# CONFIGURATION
# =====================================================

DATA = Path("data/sample/reviews_sample.csv")
CACHE = Path("data/sample/review_features.csv")
RESULTS = Path("results")

MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

ASPECTS = ["prix", "service", "qualite", "ambiance"]

N_TEXT = 6000
N_TEST = 1500
SMOOTH = 5
SEEDS = [1, 2, 3]


# =====================================================
# 1. CALCUL DES SCORES DE SENTIMENT
# =====================================================

def score_texts(classifier, texts):
    """
    Calcule un score de sentiment entre -1 et +1.

    -1 : négatif
     0 : neutre ou équilibré
    +1 : positif
    """

    if not texts:
        return []

    outputs = classifier(
        texts,
        batch_size=16,
        truncation=True,
        max_length=256,
        top_k=None
    )

    scores = []

    for output in outputs:

        positive_score = next(
            item["score"]
            for item in output
            if item["label"] == "POSITIVE"
        )

        scores.append(2 * positive_score - 1)

    return scores


# =====================================================
# 2. EXTRACTION DES CARACTERISTIQUES TEXTUELLES
# =====================================================

def text_features(reviews):
    """
    Extrait le sentiment global et les sentiments par aspect.

    Pour les aspects, chaque segment est analysé séparément
    par DistilBERT.
    """

    # Vérification du cache
    if CACHE.exists():

        cached = pd.read_csv(CACHE)

        if set(cached["review_id"]) == set(reviews["review_id"]):

            print("Scores déjà calculés, lecture de", CACHE)

            return cached

    from transformers import pipeline

    print("Chargement du modèle DistilBERT...")

    classifier = pipeline(
        "text-classification",
        model=MODEL
    )

    rows = []

    # Traitement par lots
    for start in range(0, len(reviews), 200):

        batch = reviews.iloc[start:start + 200]

        # Sentiment global
        global_scores = score_texts(
            classifier,
            batch["text"].tolist()
        )

        # Préparation des segments par aspect
        segments_text = []
        keys = []

        for i, review_text in enumerate(batch["text"]):

            for sentence in split_sentences(review_text):

                segments = split_aspect_segments(sentence)

                for item in segments:

                    segments_text.append(item["text"])

                    keys.append(
                        (i, item["aspect"])
                    )

        # Analyse des segments
        found = {}

        if segments_text:

            segment_scores = score_texts(
                classifier,
                segments_text
            )

            for key, score in zip(keys, segment_scores):

                found.setdefault(key, []).append(score)

        # Construction des caractéristiques
        for i, review_id in enumerate(batch["review_id"]):

            row = {
                "review_id": review_id,
                "global": global_scores[i]
            }

            for aspect in ASPECTS:

                values = found.get((i, aspect))

                if values is not None:

                    row[aspect] = float(np.mean(values))
                    row[f"{aspect}_present"] = 1

                else:

                    row[aspect] = 0.0
                    row[f"{aspect}_present"] = 0

            rows.append(row)

        print(
            f"{min(start + 200, len(reviews))}/"
            f"{len(reviews)} avis analysés",
            flush=True
        )

    # Enregistrement des caractéristiques
    features = pd.DataFrame(rows)

    CACHE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    features.to_csv(
        CACHE,
        index=False
    )

    print("Caractéristiques enregistrées :", CACHE)

    return features


# =====================================================
# 3. MOYENNES HISTORIQUES
# =====================================================

def add_history_means(data, history):
    """
    Calcule les moyennes lissées des notes historiques
    par utilisateur et par restaurant.
    """

    data = data.copy()

    mean = history["stars"].mean()

    for column, name in [
        ("user_id", "moy_user"),
        ("business_id", "moy_resto")
    ]:

        stats = history.groupby(column)["stars"].agg(
            ["sum", "count"]
        )

        smoothed = (
            stats["sum"] + SMOOTH * mean
        ) / (
            stats["count"] + SMOOTH
        )

        data[name] = (
            data[column]
            .map(smoothed)
            .fillna(mean)
        )

    return data


# =====================================================
# 4. EVALUATION DES MODELES
# =====================================================

def evaluate_models(data):

    base = ["moy_user", "moy_resto"]

    # Quatre configurations expérimentales
    configs = {

        "1_sans_texte": base,

        "2_sentiment_global": base + [
            "global"
        ],

        "3_aspects": base + ASPECTS + [
            f"{a}_present" for a in ASPECTS
        ],

        "4_global_plus_aspects": base + [
            "global"
        ] + ASPECTS + [
            f"{a}_present" for a in ASPECTS
        ]
    }

    results = []

    for seed in SEEDS:

        shuffled = data.sample(
            frac=1,
            random_state=seed
        )

        test = shuffled.iloc[:N_TEST]
        train = shuffled.iloc[N_TEST:]

        print(f"\nÉvaluation : graine {seed}")

        for config, columns in configs.items():

            models = {

                "regression_lineaire": LinearRegression(),

                "lightgbm": LGBMRegressor(
                    n_estimators=200,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=50,
                    random_state=seed,
                    verbose=-1
                )
            }

            for name, model in models.items():

                model.fit(
                    train[columns],
                    train["stars"]
                )

                predictions = model.predict(
                    test[columns]
                )

                predictions = np.clip(
                    predictions,
                    1,
                    5
                )

                rmse = np.sqrt(
                    mean_squared_error(
                        test["stars"],
                        predictions
                    )
                )

                mae = mean_absolute_error(
                    test["stars"],
                    predictions
                )

                results.append({
                    "config": config,
                    "modele": name,
                    "graine": seed,
                    "rmse": rmse,
                    "mae": mae
                })

                print(
                    f"{config} | {name} | "
                    f"RMSE={rmse:.4f} | MAE={mae:.4f}"
                )

    return pd.DataFrame(results)


# =====================================================
# 5. PROGRAMME PRINCIPAL
# =====================================================

def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Chargement des avis Yelp...")

    reviews = pd.read_csv(DATA)

    reviews = reviews.dropna(
        subset=["text", "stars"]
    )

    # Vérification du nombre d'avis
    if len(reviews) < N_TEXT:

        raise ValueError(
            f"Nombre d'avis insuffisant : {len(reviews)}"
        )

    # Sélection des avis analysés par le Transformer
    text_part = reviews.sample(
        n=N_TEXT,
        random_state=42
    )

    # Historique indépendant
    history = reviews.drop(
        text_part.index
    )

    print("Avis analysés :", len(text_part))
    print("Avis historiques :", len(history))

    # Extraction des caractéristiques
    features = text_features(text_part)

    data = text_part.merge(
        features,
        on="review_id",
        how="inner"
    )

    # Moyennes historiques
    data = add_history_means(
        data,
        history
    )

    print("\nPréparation des données terminée.")

    # Vérification des colonnes
    required_columns = [
        "stars",
        "moy_user",
        "moy_resto",
        "global"
    ] + ASPECTS + [
        f"{a}_present" for a in ASPECTS
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:

        raise ValueError(
            f"Colonnes manquantes : {missing}"
        )

    # Lancement des expériences
    results = evaluate_models(data)

    # Tableau final : moyenne et écart-type
    table = (
        results
        .groupby(["config", "modele"])[
            ["rmse", "mae"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )

    # Sauvegarde des résultats
    table.to_csv(
        RESULTS / "metrics.csv"
    )

    results.to_csv(
        RESULTS / "metrics_detailed.csv",
        index=False
    )

    print("\n====================================")
    print("RÉSULTATS FINAUX")
    print("====================================")

    print(table.to_string())

    print("\nFichiers enregistrés dans :", RESULTS)


if __name__ == "__main__":
    main()
