
"""Détection des aspects par mots-clés."""
import re
from collections import Counter

ASPECT_KEYWORDS = {
    "prix": [
        "price", "prices", "cheap", "expensive", "overpriced",
        "pricey", "affordable", "reasonable", "cost", "value"
    ],
    "service": [
        "service", "waiter", "waitress", "server", "staff",
        "rude", "friendly", "host", "manager", "bartender"
    ],
    "qualite": [
        "food", "dish", "dishes", "taste", "flavor", "meal",
        "delicious", "fresh", "portion", "portions", "menu",
        "tasty", "bland"
    ],
    "ambiance": [
        "ambiance", "ambience", "atmosphere", "music", "decor",
        "vibe", "noisy", "cozy", "seating", "lighting", "dark",
        "clean", "conditioned", "room", "interior", "patio",
        "theme", "space"
    ],
}


def split_sentences(text):
    """Découpe un avis en phrases."""
    return [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if s.strip()
    ]


def count_aspects(sentence):
    """Compte les mots-clés associés à chaque aspect."""
    words = re.findall(r"[a-zéèàç]+", sentence.lower())
    counts = Counter()

    for aspect, keywords in ASPECT_KEYWORDS.items():
        counts[aspect] = sum(
            1 for word in words if word in keywords
        )

    return {a: c for a, c in counts.items() if c > 0}


def detect_aspects(sentence):
    """Retourne les aspects détectés."""
    return list(count_aspects(sentence).keys())


def primary_aspect(sentence):
    """Retourne l'aspect le plus mentionné."""
    counts = count_aspects(sentence)

    if not counts:
        return None

    return max(counts, key=counts.get)


def split_aspect_segments(sentence):
    """
    Sépare les segments autour des connecteurs d'opposition
    et associe chaque segment aux aspects détectés.
    """
    segments = re.split(
        r"\b(?:but|however|although|whereas|while|yet)\b",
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
