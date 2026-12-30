
"""Évaluation du sentiment DistilBERT sur les phrases annotées manuellement."""

import pandas as pd
from transformers import pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from pathlib import Path

INPUT = Path("data/annotated/sentences_eval2.csv")
OUTPUT = Path("results/sentiment_evaluation.csv")

MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def main():
    df = pd.read_csv(INPUT, dtype=str, keep_default_na=False)

    df["phrase"] = df["phrase"].str.strip()
    df["polarite"] = df["polarite"].str.strip().str.lower()

    # Le modèle SST-2 prédit uniquement positif ou négatif.
    df = df[df["polarite"].isin(["positif", "negatif"])].copy()

    if df.empty:
        raise SystemExit("Aucune phrase positive ou négative annotée.")

    print(f"Nombre de phrases évaluées : {len(df)}")
    print("Chargement de DistilBERT...")

    classifier = pipeline(
        "text-classification",
        model=MODEL
    )

    predictions = []

    texts = df["phrase"].tolist()

    for start in range(0, len(texts), 16):
        batch = texts[start:start + 16]
        outputs = classifier(
            batch,
            truncation=True,
            max_length=256
        )

        for output in outputs:
            if output["label"] == "POSITIVE":
                predictions.append("positif")
            else:
                predictions.append("negatif")

    df["prediction"] = predictions

    print("\n=== ÉVALUATION DU SENTIMENT ===")
    print("Accuracy :", round(
        accuracy_score(df["polarite"], df["prediction"]), 4
    ))

    print("\nRapport de classification :")
    print(classification_report(
        df["polarite"],
        df["prediction"],
        labels=["positif", "negatif"],
        target_names=["positif", "negatif"],
        zero_division=0
    ))

    print("Matrice de confusion :")
    print(confusion_matrix(
        df["polarite"],
        df["prediction"],
        labels=["positif", "negatif"]
    ))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    neutral_count = (pd.read_csv(
        INPUT, dtype=str, keep_default_na=False
    )["polarite"].str.lower() == "neutre").sum()

    print(f"\nPhrases neutres exclues : {neutral_count}")
    print("Résultats sauvegardés dans :", OUTPUT)


if __name__ == "__main__":
    main()
