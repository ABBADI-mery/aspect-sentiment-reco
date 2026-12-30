
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Lecture des résultats
df = pd.read_csv(RESULTS / "metrics.csv", header=[0, 1], index_col=[0, 1])

# Remettre les index sous forme de colonnes
df = df.reset_index()

df.columns = [
    "config", "modele",
    "rmse_mean", "rmse_std",
    "mae_mean", "mae_std"
]

# Noms lisibles
names = {
    "1_sans_texte": "Sans texte",
    "2_sentiment_global": "Sentiment global",
    "3_aspects": "Aspects seuls",
    "4_global_plus_aspects": "Global + aspects"
}

df["configuration"] = df["config"].map(names)

# 1. Comparaison RMSE pour LightGBM
lgbm = df[df["modele"] == "lightgbm"]

plt.figure(figsize=(9, 5))
plt.bar(
    lgbm["configuration"],
    lgbm["rmse_mean"],
    yerr=lgbm["rmse_std"],
    capsize=5
)
plt.ylabel("RMSE")
plt.title("Comparaison du RMSE - LightGBM")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(FIGURES / "comparaison_rmse.png", dpi=300)
plt.close()

# 2. Comparaison MAE pour LightGBM
plt.figure(figsize=(9, 5))
plt.bar(
    lgbm["configuration"],
    lgbm["mae_mean"],
    yerr=lgbm["mae_std"],
    capsize=5
)
plt.ylabel("MAE")
plt.title("Comparaison du MAE - LightGBM")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(FIGURES / "comparaison_mae.png", dpi=300)
plt.close()

# 3. Comparaison des deux modèles
plt.figure(figsize=(9, 5))

for modele in df["modele"].unique():
    subset = df[df["modele"] == modele]
    plt.plot(
        subset["configuration"],
        subset["rmse_mean"],
        marker="o",
        label=modele
    )

plt.ylabel("RMSE")
plt.title("Comparaison des modèles de prédiction")
plt.xticks(rotation=15)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES / "comparaison_modeles.png", dpi=300)
plt.close()

print("Graphiques créés dans :", FIGURES)
