"""Tire 200 phrases contenant un aspect, à annoter à la main."""
import pandas as pd

from src.aspects import split_sentences, detect_aspects

reviews = pd.read_csv("data/sample/reviews_sample.csv")
rows = []
for text in reviews["text"].dropna():
    for sentence in split_sentences(text):
        aspects = detect_aspects(sentence)
        if aspects:
            rows.append({"phrase": sentence, "aspect_auto": ";".join(aspects)})

candidates = pd.DataFrame(rows).drop_duplicates("phrase")
sample = candidates.sample(n=min(200, len(candidates)), random_state=42)
sample["aspect"] = ""      # à remplir à la main : prix, service, qualite, ambiance, aucun
sample["polarite"] = ""    # à remplir à la main : positif, negatif, neutre
sample.to_csv("data/annotated/sentences.csv", index=False, encoding="utf-8")
print(f"{len(candidates)} phrases candidates, {len(sample)} exportées pour annotation")