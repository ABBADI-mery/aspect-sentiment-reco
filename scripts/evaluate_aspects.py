"""Évalue la détection d'aspects par mots-clés sur un jeu annoté.

Usage :
    python -m scripts.evaluate_aspects                              # jeu de test (sentences_eval2.csv)
    python -m scripts.evaluate_aspects data/annotated/sentences.csv # jeu de développement
"""
import sys

import pandas as pd
from sklearn.metrics import classification_report

from src.aspects import detect_aspects, primary_aspect

path = sys.argv[1] if len(sys.argv) > 1 else "data/annotated/sentences_eval2.csv"
print(f"Jeu évalué : {path}\n")

df = pd.read_csv(path, dtype=str, keep_default_na=False)
df["aspect"] = df["aspect"].str.strip()
df = df[df["aspect"] != ""]
if df.empty:
    raise SystemExit(f"Aucune phrase annotée dans {path} : remplissez la colonne aspect.")

# Prédiction : premier aspect détecté, sinon "aucun"
df["pred"] = df["phrase"].apply(lambda s: primary_aspect(s) or "aucun")

print("=== Rapport de classification (aspect principal) ===")
print(classification_report(df["aspect"], df["pred"], zero_division=0))

# Couverture : l'aspect annoté figure-t-il parmi les aspects détectés ?
df["couvert"] = df.apply(lambda r: r["aspect"] in detect_aspects(r["phrase"]), axis=1)
print(f"Aspect annoté détecté par les mots-clés : {df['couvert'].mean():.3f}")