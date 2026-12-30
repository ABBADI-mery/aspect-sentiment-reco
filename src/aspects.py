
"""Détection des aspects dans les avis clients."""

import re
from collections import Counter


ASPECT_KEYWORDS = {
    "prix": [
        "price", "prices", "cheap", "expensive", "overpriced",
        "pricey", "affordable", "reasonable", "cost", "value",
        "worth", "inexpensive", "decently priced", "high price",
        "low price", "good deal", "too much"
    ],

    "service": [
        "service", "waiter", "waitress", "server", "staff",
        "rude", "friendly", "host", "manager", "bartender",
        "cashier", "attentive", "helpful", "unfriendly",
        "customer service", "wait time", "waiting time",
        "slow service", "poor service", "delivery time",
        "understaffed"
    ],

    "qualite": [
        "food", "dish", "dishes", "taste", "flavor", "flavour",
        "meal", "delicious", "fresh", "portion", "portions",
        "menu", "tasty", "bland", "salty", "spicy", "cold",
        "hot", "greasy", "tasteless", "overcooked",
        "undercooked", "ingredients", "appetizer", "dessert",
        "breakfast", "lunch", "dinner", "pizza", "burger",
        "chicken", "meat", "sauce", "drink", "drinks"
    ],

    "ambiance": [
        "ambiance", "ambience", "atmosphere", "music", "decor",
        "decoration", "vibe", "noisy", "cozy", "seating",
        "lighting", "dark", "clean", "dirty", "interior",
        "patio", "theme", "space", "environment", "quiet",
        "comfortable", "room", "air conditioning",
        "air conditioned", "crowded"
    ],
}


def normalize_text(text):
    """Convertit le texte en minuscules."""
    if not isinstance(text, str):
        return ""

    return text.lower().strip()


def split_sentences(text):
    """Découpe un avis en phrases."""
    text = normalize_text(text)

    if not text:
        return []

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def contains_keyword(text, keyword):
    """Vérifie la présence d'un mot ou d'une expression."""
    pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
    return re.search(pattern, text) is not None


def count_aspects(sentence):
    """Compte les mots-clés associés à chaque aspect."""
    text = normalize_text(sentence)
    counts = Counter()

    for aspect, keywords in ASPECT_KEYWORDS.items():
        for keyword in keywords:
            if contains_keyword(text, keyword):
                counts[aspect] += 1

    # Le mot slow indique le service seulement dans
    # un contexte lié à l'attente ou au personnel.
    if contains_keyword(text, "slow"):
        service_context = [
            "waiter", "waitress", "server", "staff",
            "service", "waiting", "wait", "delivery"
        ]

        if any(contains_keyword(text, word) for word in service_context):
            counts["service"] += 1

    return {
        aspect: count
        for aspect, count in counts.items()
        if count > 0
    }


def detect_aspects(sentence):
    """Retourne tous les aspects détectés."""
    return list(count_aspects(sentence).keys())


def primary_aspect(sentence):
    """Retourne l'aspect ayant le plus de mots-clés."""
    counts = count_aspects(sentence)

    if not counts:
        return None

    return max(counts, key=counts.get)


def split_aspect_segments(sentence):
    """
    Sépare une phrase autour des connecteurs de coordination
    et d'opposition, puis associe chaque segment aux aspects
    détectés dans ce segment.

    Limite : si un segment contient plusieurs aspects,
    le même texte peut être associé à chacun d'eux.
    """

    if not isinstance(sentence, str) or not sentence.strip():
        return []

    segments = re.split(
        r"\b(?:and|but|however|although|whereas|while|yet)\b",
        sentence,
        flags=re.IGNORECASE
    )

    results = []

    for segment in segments:
        segment = segment.strip(" ,.;!?")

        if not segment:
            continue

        aspects = detect_aspects(segment)

        for aspect in aspects:
            results.append({
                "aspect": aspect,
                "text": segment
            })

    return results
