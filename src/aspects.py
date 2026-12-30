"""Détection des aspects par mots-clés."""
import re

ASPECT_KEYWORDS = {
    "prix": ["price", "prices", "cheap", "expensive", "value", "worth", "pricey"],
    "service": ["service", "waiter", "waitress", "server", "staff", "rude", "friendly", "host"],
    "qualite": ["food", "dish", "dishes", "taste", "flavor", "meal", "delicious", "fresh", "portion"],
    "ambiance": ["ambiance", "ambience", "atmosphere", "music", "decor", "vibe", "noisy", "cozy", "seating"],
}


def split_sentences(text):
    """Découpe un avis en phrases (approximation par la ponctuation)."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def detect_aspects(sentence):
    """Renvoie la liste des aspects dont au moins un mot-clé apparaît dans la phrase."""
    words = set(re.findall(r"[a-zéèàç]+", sentence.lower()))
    return [aspect for aspect, kws in ASPECT_KEYWORDS.items() if words & set(kws)]