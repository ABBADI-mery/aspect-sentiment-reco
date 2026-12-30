
"""
Analyse de sentiment global et par aspect avec DistilBERT.
Prediction des notes avec evaluation chronologique.

Protocole :
- Historique initial : jusqu'a 2018
- Entrainement : 2019-2020
- Test : 2021-2022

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

# Nouveau cache : ne remplace pas l'ancien
CACHE = Path("data/sample/review_features_temporal.csv")

RESULTS = Path("results")

MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

ASPECTS = ["prix", "service", "qualite", "ambiance"]

SMOOTH = 5
SEEDS = [1, 2, 3]

TRAIN_START = 2019
TRAIN_END = 2020
TEST_START = 2021
TEST_END = 2022

CACHE_VERSION = "temporal_v1"


# =====================================================
# 1. CALCUL DES SCORES DE SENTIMENT
# =====================================================

def score_texts(classifier, texts):
    """
    Calcule un score de sentiment entre -1 et +1.

    -1 : sentiment negatif
     0 : sentiment equilibre
    +1 : sentiment positif

    Le score est calcule a partir de la probabilite
    de la classe POSITIVE du modele SST-2.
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

        # Compatibilite avec les differents formats
        if isinstance(output, dict):
            output = [output]

        positive_score = next(
            item["score"]
            for item in output
            if item["label"].upper() == "POSITIVE"
        )

        scores.append(2 * positive_score - 1)

    return scores


# =====================================================
# 2. EXTRACTION DES CARACTERISTIQUES TEXTUELLES
# =====================================================

def text_features(reviews):
    """
    Extrait :
    - le sentiment global de chaque avis ;
    - le sentiment pour chaque aspect ;
    - la presence ou l'absence de chaque aspect.

    Les segments sont detectes avec le module aspects.py
    puis analyses avec le modele DistilBERT.
    """

    reviews = reviews.reset_index(drop=True).copy()

    # Verification du cache
    if CACHE.exists():

        cached = pd.read_csv(CACHE)

        required_cache_columns = (
            ["review_id", "global"]
            + ASPECTS
            + [f"{a}_present" for a in ASPECTS]
            + ["cache_version"]
        )

        cache_is_valid = (
            all(c in cached.columns for c in required_cache_columns)
            and cached["cache_version"].eq(CACHE_VERSION).all()
            and len(cached) == len(reviews)
            and cached["review_id"].is_unique
            and set(cached["review_id"]) == set(reviews["review_id"])
        )

        if cache_is_valid:

            print("Cache temporel valide : lecture de", CACHE)

            # Conserver exactement l'ordre des avis
            cached = (
                reviews[["review_id"]]
                .merge(cached, on="review_id", how="left")
            )

            return cached.drop(columns=["cache_version"])

        print("Cache absent ou incompatible : recalcul necessaire.")

    from transformers import pipeline

    print("Chargement du modele DistilBERT...")

    classifier = pipeline(
        "text-classification",
        model=MODEL,
        tokenizer=MODEL,
        device=-1
    )

    rows = []

    # Traitement par lots
    batch_size = 200

    for start in range(0, len(reviews), batch_size):

        batch = reviews.iloc[start:start + batch_size]

        # Sentiment global
        global_scores = score_texts(
            classifier,
            batch["text"].fillna("").astype(str).tolist()
        )

        # Preparation des segments par aspect
        segments_text = []
        keys = []

        for i, review_text in enumerate(batch["text"]):

            for sentence in split_sentences(review_text):

                segments = split_aspect_segments(sentence)

                for item in segments:

                    segments_text.append(item["text"])
                    keys.append((i, item["aspect"]))

        # Analyse des segments
        found = {}

        if segments_text:

            segment_scores = score_texts(
                classifier,
                segments_text
            )

            for key, score in zip(keys, segment_scores):

                found.setdefault(key, []).append(score)

        # Construction des caracteristiques
        for i, review_id in enumerate(batch["review_id"]):

            row = {
                "review_id": review_id,
                "global": global_scores[i]
            }

            for aspect in ASPECTS:

                values = found.get((i, aspect))

                if values:

                    row[aspect] = float(np.mean(values))
                    row[f"{aspect}_present"] = 1

                else:

                    row[aspect] = 0.0
                    row[f"{aspect}_present"] = 0

            rows.append(row)

        print(
            f"{min(start + batch_size, len(reviews))}/"
            f"{len(reviews)} avis analyses",
            flush=True
        )

    features = pd.DataFrame(rows)

    features["cache_version"] = CACHE_VERSION

    CACHE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    features.to_csv(
        CACHE,
        index=False
    )

    print("Caracteristiques enregistrees :", CACHE)

    return features.drop(columns=["cache_version"])


# =====================================================
# 3. CALCUL DES MOYENNES HISTORIQUES
# =====================================================

def add_history_means(data, history):
    """
    Calcule les moyennes lissees des notes historiques
    par utilisateur et par restaurant.

    Important :
    seules les notes presentes dans 'history' sont utilisees.
    """

    data = data.copy()

    if history.empty:
        raise ValueError("L'historique est vide.")

    global_mean = history["stars"].mean()

    for column, name in [
        ("user_id", "moy_user"),
        ("business_id", "moy_resto")
    ]:

        stats = history.groupby(column)["stars"].agg(
            ["sum", "count"]
        )

        smoothed = (
            stats["sum"] + SMOOTH * global_mean
        ) / (
            stats["count"] + SMOOTH
        )

        data[name] = (
            data[column]
            .map(smoothed)
            .fillna(global_mean)
        )

    return data


# =====================================================
# 4. EVALUATION DES MODELES
# =====================================================

def evaluate_models(train, test):
    """
    Entraine les modeles sur 2019-2020 et les evalue
    sur 2021-2022.

    La separation chronologique ne change pas entre les graines.
    Les graines servent uniquement a controler LightGBM.
    """

    base = ["moy_user", "moy_resto"]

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

        print(f"\nEvaluation - graine {seed}")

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
                    "mae": mae,
                    "train_size": len(train),
                    "test_size": len(test),
                    "train_period": "2019-2020",
                    "test_period": "2021-2022"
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

    required_columns = [
        "review_id",
        "user_id",
        "business_id",
        "stars",
        "text",
        "date"
    ]

    missing = [
        column for column in required_columns
        if column not in reviews.columns
    ]

    if missing:
        raise ValueError(
            f"Colonnes manquantes dans le dataset : {missing}"
        )

    # Nettoyage
    reviews = reviews.dropna(
        subset=["text", "stars", "date"]
    ).copy()

    reviews["stars"] = pd.to_numeric(
        reviews["stars"],
        errors="coerce"
    )

    reviews["date"] = pd.to_datetime(
        reviews["date"],
        errors="coerce"
    )

    reviews = reviews.dropna(
        subset=["stars", "date"]
    ).copy()

    reviews["year"] = reviews["date"].dt.year

    # -------------------------------------------------
    # Construction des periodes chronologiques
    # -------------------------------------------------

    initial_history = reviews[
        reviews["year"] < TRAIN_START
    ].copy()

    train_reviews = reviews[
        (reviews["year"] >= TRAIN_START)
        & (reviews["year"] <= TRAIN_END)
    ].copy()

    test_reviews = reviews[
        (reviews["year"] >= TEST_START)
        & (reviews["year"] <= TEST_END)
    ].copy()

    if initial_history.empty:
        raise ValueError("Aucun avis historique avant 2019.")

    if train_reviews.empty:
        raise ValueError("Aucun avis disponible pour 2019-2020.")

    if test_reviews.empty:
        raise ValueError("Aucun avis disponible pour 2021-2022.")

    print("\n========== SEPARATION TEMPORELLE ==========")

    print("Historique jusqu'a 2018 :", len(initial_history))
    print("Entrainement 2019-2020 :", len(train_reviews))
    print("Test 2021-2022 :", len(test_reviews))

    print("\nMoyenne historique initiale :",
          round(initial_history["stars"].mean(), 4))

    # -------------------------------------------------
    # Extraction des sentiments sur train + test
    # -------------------------------------------------

    recent_reviews = pd.concat(
        [train_reviews, test_reviews],
        ignore_index=True
    )

    print("\nAvis a analyser avec DistilBERT :", len(recent_reviews))

    features = text_features(recent_reviews)

    recent_data = recent_reviews.merge(
        features,
        on="review_id",
        how="inner",
        validate="one_to_one"
    )

    # -------------------------------------------------
    # Caracteristiques historiques du train
    # -------------------------------------------------

    train_data = recent_data[
        (recent_data["year"] >= TRAIN_START)
        & (recent_data["year"] <= TRAIN_END)
    ].copy()

    train_data = add_history_means(
        train_data,
        initial_history
    )

    # -------------------------------------------------
    # Caracteristiques historiques du test
    # -------------------------------------------------

    # Au moment de predire 2021-2022, les avis 2019-2020
    # sont deja connus. Ils peuvent donc enrichir l'historique.
    history_until_2020 = reviews[
        reviews["year"] <= TRAIN_END
    ].copy()

    test_data = recent_data[
        (recent_data["year"] >= TEST_START)
        & (recent_data["year"] <= TEST_END)
    ].copy()

    test_data = add_history_means(
        test_data,
        history_until_2020
    )

    print("\n========== DONNEES PREPAREES ==========")

    print("Taille entrainement :", len(train_data))
    print("Taille test :", len(test_data))

    # -------------------------------------------------
    # Verification des caracteristiques
    # -------------------------------------------------

    required_features = [
        "stars",
        "moy_user",
        "moy_resto",
        "global"
    ] + ASPECTS + [
        f"{a}_present" for a in ASPECTS
    ]

    for dataset_name, dataset in [
        ("entrainement", train_data),
        ("test", test_data)
    ]:

        missing = [
            column for column in required_features
            if column not in dataset.columns
        ]

        if missing:
            raise ValueError(
                f"Caracteristiques manquantes dans {dataset_name} : {missing}"
            )

        if dataset[required_features].isna().any().any():
            raise ValueError(
                f"Valeurs manquantes dans les caracteristiques de {dataset_name}."
            )

    # -------------------------------------------------
    # Sauvegarde du resume de la separation
    # -------------------------------------------------

    split_summary = pd.DataFrame([

        {
            "periode": "Historique initial",
            "annees": "jusqu'a 2018",
            "nombre_avis": len(initial_history),
            "utilisation": "Calcul des moyennes historiques du train"
        },

        {
            "periode": "Entrainement",
            "annees": "2019-2020",
            "nombre_avis": len(train_data),
            "utilisation": "Apprentissage des modeles"
        },

        {
            "periode": "Test",
            "annees": "2021-2022",
            "nombre_avis": len(test_data),
            "utilisation": "Evaluation finale"
        }

    ])

    split_summary.to_csv(
        RESULTS / "temporal_split_summary.csv",
        index=False
    )

    # -------------------------------------------------
    # Evaluation
    # -------------------------------------------------

    results = evaluate_models(
        train_data,
        test_data
    )

    # Moyenne et ecart-type sur les graines
    table = (
        results
        .groupby(["config", "modele"])[["rmse", "mae"]]
        .agg(["mean", "std"])
        .round(4)
    )

    # Sauvegarde sans toucher aux anciens resultats
    table.to_csv(
        RESULTS / "metrics_temporal.csv"
    )

    results.to_csv(
        RESULTS / "metrics_temporal_detailed.csv",
        index=False
    )

    print("\n========================================")
    print("RESULTATS DE L'EVALUATION TEMPORELLE")
    print("========================================")

    print(table.to_string())

    print("\nFichiers enregistres :")
    print(RESULTS / "metrics_temporal.csv")
    print(RESULTS / "metrics_temporal_detailed.csv")
    print(RESULTS / "temporal_split_summary.csv")


if __name__ == "__main__":
    main()
