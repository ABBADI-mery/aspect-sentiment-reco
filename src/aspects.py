"""Détection des aspects par mots-clés."""
import re
from collections import Counter

ASPECT_KEYWORDS = {
    "prix": ["price", "prices", "cheap", "expensive", "overpriced", "pricey", "affordable", "reasonable", "cost", "value"],
    "service": ["service", "waiter", "waitress", "server", "staff", "rude", "friendly", "host", "manager", "bartender"],
    "qualite": ["food", "dish", "dishes", "taste", "flavor", "meal", "delicious", "fresh", "portion", "portions", "menu", "tasty", "bland"],
    "ambiance": ["ambiance", "ambience", "atmosphere", "music", "decor", "vibe", "noisy", "cozy", "seating", "lighting", "dark", "clean", "conditioned", "room", "interior", "patio", "theme", "space"],
}


def split_sentences(text):
    """Découpe un avis en phrases (approximation par la ponctuation)."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def count_aspects(sentence):
    """Compte, pour chaque aspect, le nombre de mots-clés présents dans la phrase."""
    words = re.findall(r"[a-zéèàç]+", sentence.lower())
    counts = Counter()
    for aspect, kws in ASPECT_KEYWORDS.items():
        counts[aspect] = sum(1 for w in words if w in kws)
    return {a: c for a, c in counts.items() if c > 0}


def detect_aspects(sentence):
    """Renvoie la liste des aspects dont au moins un mot-clé apparaît dans la phrase."""
    return list(count_aspects(sentence).keys())


def primary_aspect(sentence):
    """Renvoie l'aspect le plus mentionné dans la phrase, ou None si aucun mot-clé."""
    counts = count_aspects(sentence)
    if not counts:
        return None
    return max(counts, key=counts.get)