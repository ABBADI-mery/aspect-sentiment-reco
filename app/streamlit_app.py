
import streamlit as st
import pandas as pd
from transformers import pipeline

from src.aspects import detect_aspects, split_sentences


MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

ASPECT_NAMES = {
    "prix": "Prix",
    "service": "Service",
    "qualite": "Qualité",
    "ambiance": "Ambiance"
}


# Chargement du modèle une seule fois
@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model=MODEL
    )


def analyze_review(review, classifier):
    sentences = split_sentences(review)

    results = []

    for sentence in sentences:
        aspects = detect_aspects(sentence)

        # Analyse du sentiment de la phrase
        output = classifier(
            sentence,
            truncation=True,
            max_length=256
        )[0]

        sentiment = (
            "Positif"
            if output["label"] == "POSITIVE"
            else "Négatif"
        )

        confidence = output["score"]

        if not aspects:
            results.append({
                "Phrase": sentence,
                "Aspect": "Aucun aspect détecté",
                "Sentiment": sentiment,
                "Confiance": round(confidence * 100, 2)
            })
        else:
            for aspect in aspects:
                results.append({
                    "Phrase": sentence,
                    "Aspect": ASPECT_NAMES.get(aspect, aspect),
                    "Sentiment": sentiment,
                    "Confiance": round(confidence * 100, 2)
                })

    return pd.DataFrame(results)


# Configuration de la page
st.set_page_config(
    page_title="Analyse de sentiment par aspect",
    page_icon="⭐",
    layout="wide"
)

st.title("Analyse de sentiment par aspect")
st.write(
    "Analyse automatique des avis clients avec "
    "détection des aspects et classification du sentiment."
)

st.divider()

st.subheader("Saisir un avis client")

review = st.text_area(
    "Écrivez votre avis en anglais :",
    placeholder=(
        "Example: The food was delicious, "
        "but the service was very slow. "
        "The prices were reasonable."
    ),
    height=150
)

if st.button("Analyser l'avis", type="primary"):
    if not review.strip():
        st.warning("Veuillez saisir un avis avant de lancer l'analyse.")

    else:
        with st.spinner("Analyse en cours..."):
            try:
                classifier = load_model()
                results = analyze_review(review, classifier)

                st.success("Analyse terminée !")

                st.subheader("Résultats de l'analyse")

                # Tableau détaillé
                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                # Résumé par aspect
                detected = results[
                    results["Aspect"] != "Aucun aspect détecté"
                ]

                if not detected.empty:
                    st.subheader("Résumé par aspect")

                    summary = (
                        detected.groupby("Aspect")["Sentiment"]
                        .value_counts()
                        .unstack(fill_value=0)
                    )

                    st.bar_chart(summary)

                    st.subheader("Interprétation")

                    for aspect in detected["Aspect"].unique():
                        subset = detected[
                            detected["Aspect"] == aspect
                        ]

                        positive = (
                            subset["Sentiment"] == "Positif"
                        ).sum()

                        negative = (
                            subset["Sentiment"] == "Négatif"
                        ).sum()

                        st.write(
                            f"**{aspect}** : "
                            f"{positive} phrase(s) positive(s), "
                            f"{negative} phrase(s) négative(s)."
                        )
                else:
                    st.info(
                        "Aucun aspect connu n'a été détecté dans cet avis."
                    )

                st.caption(
                    "Remarque : le sentiment est calculé au niveau "
                    "de la phrase. Si une phrase contient plusieurs "
                    "aspects, le même sentiment est associé à chacun."
                )

            except Exception as error:
                st.error(f"Une erreur est survenue : {error}")

st.divider()

st.caption(
    "Projet Master Intelligence Artificielle — "
    "Analyse de sentiment par aspects dans les avis."
)
