
"""Préparation d'un fichier d'annotations de référence à vérifier."""

from pathlib import Path
import pandas as pd

SOURCE = Path("data/annotated/sentences_eval2.csv")
DESTINATION = Path("data/annotated/sentences_eval2_gold.csv")

# Annotations proposées pour les 17 phrases examinées.
PROPOSED_ANNOTATIONS = {
    "$7 for RW Caipirinha, yummmyy, fresh and well made, enough alcohol Service - GREAT 4.5 stars.":
        "prix;qualite;service",

    "This place used to have good food and good service.":
        "qualite;service",

    "An updated look has given this restaurant fresh and clean look!":
        "ambiance",

    'When I asked the manager on duty he told me "it must have fallen off the menu" REALLY?':
        "service",

    "Steak burro good meat n flavor, bacon burro verrrrry good, service above par, ample sizes, good pricing, better then most Taco shops on St.":
        "prix;qualite;service",

    "The food was good, service Fantastic and every kid had a blast!!":
        "qualite;service",

    "it was better food and service":
        "qualite;service",

    "The food was overpriced, and the waitress took forever to take my order.":
        "prix;service",

    "The pizza is always delicious, and the staff is really friendly, including the world's nicest delivery guy.":
        "qualite;service",

    "Despite our food coming out quite slowly, our waitress was excellent and the food was tasty.":
        "qualite;service",

    "Overall, there is a nice atmosphere, good service, and great food!":
        "ambiance;qualite;service",

    "Lovely outdoor patio, many things on the menu that I would've like to try another day.":
        "ambiance",

    "Other than that, cool venue, nifty little menu for food and beverages, nicely priced, great outdoor patio, and they bring in some great musicians!":
        "ambiance;prix",

    "Food is amazing staff is great!":
        "qualite;service",

    "The food was great, the drinks lovely...but the service he provided was astounding!!!":
        "qualite;service",

    "We then ordered room service and our order was incorrect.":
        "service",

    "Service is good at times and other times there no where to be seen but the endless food makes up for it.":
        "qualite;service",
}

# Les quatre phrases précédemment annotées "aucun".
# Proposition à vérifier : elles parlent toutes de nourriture.
NO_OPINION_PHRASES = {
    "I have learned that the Chinese food that I grew up with on the East Coast is different from Tucson.": "qualite",

    "They offer it as a side dish and an entree.": "qualite",

    "First time to New Orleans and this is the first meal.": "qualite",

    "Or you just come for an appetizer type of food.": "qualite",
}

# Phrase dont l'annotation reste incertaine.
UNCERTAIN_PHRASE = (
    "The sellers are fresh and the service is with a smile"
)


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Fichier source introuvable : {SOURCE}")

    df = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)

    df["aspects_gold"] = ""
    df["annotation_status"] = "a_verifier"

    for index, row in df.iterrows():
        phrase = row["phrase"].strip()

        if phrase in PROPOSED_ANNOTATIONS:
            df.at[index, "aspects_gold"] = PROPOSED_ANNOTATIONS[phrase]
            df.at[index, "annotation_status"] = "proposition_a_valider"

        elif phrase in NO_OPINION_PHRASES:
            df.at[index, "aspects_gold"] = NO_OPINION_PHRASES[phrase]
            df.at[index, "annotation_status"] = "proposition_neutre_a_valider"

        elif phrase == UNCERTAIN_PHRASE:
            df.at[index, "annotation_status"] = "incertain_a_verifier"

    df.to_csv(DESTINATION, index=False, encoding="utf-8-sig")

    print("Fichier créé :", DESTINATION)
    print("Nombre total de phrases :", len(df))
    print("\nÉtat des annotations :")
    print(df["annotation_status"].value_counts().to_string())

    print("\nPhrases encore à vérifier :")
    print(
        df.loc[
            df["annotation_status"] == "incertain_a_verifier",
            "phrase"
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
