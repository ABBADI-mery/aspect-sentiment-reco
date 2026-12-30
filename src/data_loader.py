"""Filtrage des restaurants Yelp et échantillonnage des avis."""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
SAMPLE = Path("data/sample")
BUSINESS_FILE = RAW / "yelp_academic_dataset_business.json"
REVIEW_FILE = RAW / "yelp_academic_dataset_review.json"

N_REVIEWS = 30_000   # taille de l'échantillon d'avis
MIN_REVIEWS = 20     # on ne garde que les restaurants assez commentés
SEED = 42            # reproductibilité
CHUNK = 100_000      # lignes lues à la fois dans review.json
COLUMNS = ["review_id", "user_id", "business_id", "stars", "text", "date"]


def load_restaurants(path=BUSINESS_FILE):
    """Garde les restaurants ayant assez d'avis."""
    df = pd.read_json(path, lines=True)
    is_restaurant = df["categories"].fillna("").str.contains("Restaurants", case=False)
    enough_reviews = df["review_count"] >= MIN_REVIEWS
    return df[is_restaurant & enough_reviews].reset_index(drop=True)


def sample_reviews(restaurant_ids, path=REVIEW_FILE, n=N_REVIEWS, seed=SEED):
    """Lit review.json par morceaux et ne garde que les avis des restaurants retenus."""
    kept = []
    for chunk in pd.read_json(path, lines=True, chunksize=CHUNK):
        subset = chunk[chunk["business_id"].isin(restaurant_ids)]
        kept.append(subset[COLUMNS])
    reviews = pd.concat(kept, ignore_index=True)
    if len(reviews) > n:
        reviews = reviews.sample(n=n, random_state=seed).reset_index(drop=True)
    return reviews


def main():
    SAMPLE.mkdir(parents=True, exist_ok=True)
    restaurants = load_restaurants()
    reviews = sample_reviews(set(restaurants["business_id"]))
    restaurants.to_csv(SAMPLE / "restaurants.csv", index=False)
    reviews.to_csv(SAMPLE / "reviews_sample.csv", index=False)
    print(f"{len(restaurants)} restaurants, {len(reviews)} avis sauvegardés dans {SAMPLE}")


if __name__ == "__main__":
    main()