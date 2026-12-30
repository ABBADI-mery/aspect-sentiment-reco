
from src.aspects import detect_aspects, split_aspect_segments

tests = [
    "The food was delicious.",
    "The waiter was rude.",
    "The prices were expensive.",
    "The atmosphere was beautiful.",
    "Great food and excellent service.",
    "The food was delicious, but the service was terrible.",
    "The staff was friendly and the prices were reasonable.",
    "The food was cold and the waiter was slow.",
]

for phrase in tests:
    print("\nPhrase :", phrase)
    print("Aspects :", detect_aspects(phrase))
    print("Segments :", split_aspect_segments(phrase))
