"""Sentiment par aspect (Transformer) et ablation pour la prédiction de notes.

Usage (depuis la racine du projet) :
    python -m src.rating_model
"""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.aspects import detect_aspects, split_sentences

DATA = Path("data/sample/reviews_sample.csv")
CACHE = Path("data/sample/review_features.csv")
RESULTS = Path("results")
MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
ASPECTS = ["prix", "service", "qualite", "ambiance"]
N_TEXT = 6000      # avis analysés par le Transformer (réduire si trop lent)
N_TEST = 1500      # parmi eux, avis réservés au test
SMOOTH = 5         # lissage des moyennes utilisateur et restaurant
SEEDS = [1, 2, 3]


def score_texts(classifier, texts):
    """Score de sentiment entre -1 (négatif) et +1 (positif)."""
    outputs = classifier(texts, batch_size=16, truncation=True, max_length=256, top_k=None)
    return [2 * next(d["score"] for d in out if d["label"] == "POSITIVE") - 1 for out in outputs]


def text_features(reviews):
    """Sentiment global et par aspect. Le résultat est gardé dans CACHE."""
    if CACHE.exists():
        cached = pd.read_csv(CACHE)
        if set(cached["review_id"]) == set(reviews["review_id"]):
            print("Scores déjà calculés, lecture de", CACHE)
            return cached

    from transformers import pipeline
    classifier = pipeline("text-classification", model=MODEL)

    rows = []
    for start in range(0, len(reviews), 200):
        batch = reviews.iloc[start:start + 200]
        global_scores = score_texts(classifier, batch["text"].tolist())
        sentences, keys = [], []
        for i, text in enumerate(batch["text"]):
            for sentence in split_sentences(text):
                for aspect in detect_aspects(sentence):
                    sentences.append(sentence)
                    keys.append((i, aspect))
        found = {}
        if sentences:
            for key, score in zip(keys, score_texts(classifier, sentences)):
                found.setdefault(key, []).append(score)
        for i, review_id in enumerate(batch["review_id"]):
            row = {"review_id": review_id, "global": global_scores[i]}
            for aspect in ASPECTS:
                values = found.get((i, aspect))
                row[aspect] = float(np.mean(values)) if values else 0.0
                row[f"{aspect}_present"] = int(values is not None)
            rows.append(row)
        print(f"{min(start + 200, len(reviews))}/{len(reviews)} avis analysés", flush=True)

    features = pd.DataFrame(rows)
    features.to_csv(CACHE, index=False)
    return features


def add_history_means(data, history):
    """Moyennes lissées, calculées sur des avis absents du train et du test."""
    data = data.copy()
    mean = history["stars"].mean()
    for column, name in [("user_id", "moy_user"), ("business_id", "moy_resto")]:
        stats = history.groupby(column)["stars"].agg(["sum", "count"])
        smoothed = (stats["sum"] + SMOOTH * mean) / (stats["count"] + SMOOTH)
        data[name] = data[column].map(smoothed).fillna(mean)
    return data


def main():
    RESULTS.mkdir(exist_ok=True)
    reviews = pd.read_csv(DATA).dropna(subset=["text"])

    text_part = reviews.sample(n=N_TEXT, random_state=42)
    history = reviews.drop(text_part.index)
    data = text_part.merge(text_features(text_part), on="review_id")
    data = add_history_means(data, history)

    base = ["moy_user", "moy_resto"]
    configs = {
    "1_sans_texte": base,
    "2_sentiment_global": base + ["global"],
    "3_aspects": base + ASPECTS + [f"{a}_present" for a in ASPECTS],
    "4_global_plus_aspects": base + ["global"] + ASPECTS + [
        f"{a}_present" for a in ASPECTS
    ],
}

    results = []
    for seed in SEEDS:
        shuffled = data.sample(frac=1, random_state=seed)
        test, train = shuffled.iloc[:N_TEST], shuffled.iloc[N_TEST:]
        for config, columns in configs.items():
            models = {
                "regression_lineaire": LinearRegression(),
                "lightgbm": LGBMRegressor(n_estimators=200, learning_rate=0.03,
                                          num_leaves=15, min_child_samples=50,
                                          random_state=seed, verbose=-1),
            }
            for name, model in models.items():
                model.fit(train[columns], train["stars"])
                pred = np.clip(model.predict(test[columns]), 1, 5)
                results.append({
                    "config": config, "modele": name, "graine": seed,
                    "rmse": np.sqrt(mean_squared_error(test["stars"], pred)),
                    "mae": mean_absolute_error(test["stars"], pred),
                })

    table = (pd.DataFrame(results)
             .groupby(["config", "modele"])[["rmse", "mae"]]
             .agg(["mean", "std"])
             .round(4))
    table.to_csv(RESULTS / "metrics.csv")
    print("\n", table.to_string())


if __name__ == "__main__":
    main()