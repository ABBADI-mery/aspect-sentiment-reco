"""Tire 100 nouvelles phrases contenant un aspect, pour le jeu de test."""
import pandas as pd

from src.aspects import split_sentences, detect_aspects

DEV_FILE = "data/annotated/sentences.csv"
OUT_FILE = "data/annotated/sentences_eval2.csv"

reviews = pd.read_csv("data/sample/reviews_sample.csv")
rows = []
for text in reviews["text"].dropna():
    for sentence in split_sentences(text):
        aspects = detect_aspects(sentence)
        if aspects:
            rows.append({"phrase": sentence, "aspect_auto": ";".join(aspects)})

candidates = pd.DataFrame(rows).drop_duplicates("phrase")

# Exclure les phrases déjà utilisées pour le développement
done = set(pd.read_csv(DEV_FILE)["phrase"])
candidates = candidates[~candidates["phrase"].isin(done)]

sample = candidates.sample(n=min(100, len(candidates)), random_state=7)
sample["aspect"] = ""      # à remplir : prix, service, qualite, ambiance, aucun
sample["polarite"] = ""    # à remplir : positif, negatif, neutre
sample.to_csv(OUT_FILE, index=False, encoding="utf-8")
print(f"{len(candidates)} phrases candidates hors développement, {len(sample)} exportées dans {OUT_FILE}")