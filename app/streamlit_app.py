
import sys
from pathlib import Path

# Ajouter la racine du projet au chemin de recherche Python
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
from transformers import pipeline
from src.aspects import split_sentences, split_aspect_segments


# Configuration du modèle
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


# Conversion du résultat du modèle
def get_sentiment(output):
    sentiment = (
        "Positif"
        if output["label"] == "POSITIVE"
        else "Négatif"
    )

    confidence = round(output["score"] * 100, 2)

    return sentiment, confidence


# Analyse d'un avis client
def analyze_review(review, classifier):

    sentences = split_sentences(review)
    results = []

    for sentence in sentences:

        # Découpage de la phrase en segments
        segments = split_aspect_segments(sentence)

        # Aucun aspect détecté
        if not segments:

            output = classifier(
                sentence,
                truncation=True,
                max_length=256
            )[0]

            sentiment, confidence = get_sentiment(output)

            results.append({
                "Phrase": sentence,
                "Segment": sentence,
                "Aspect": "Aucun aspect détecté",
                "Sentiment": sentiment,
                "Confiance (%)": confidence
            })

        else:

            # Analyse indépendante de chaque segment
            for item in segments:

                segment = item["text"]
                aspect = item["aspect"]

                output = classifier(
                    segment,
                    truncation=True,
                    max_length=256
                )[0]

                sentiment, confidence = get_sentiment(output)

                results.append({
                    "Phrase": sentence,
                    "Segment": segment,
                    "Aspect": ASPECT_NAMES.get(aspect, aspect),
                    "Sentiment": sentiment,
                    "Confiance (%)": confidence
                })

    return pd.DataFrame(results)


# -----------------------------------------
# INTERFACE STREAMLIT
# -----------------------------------------

st.set_page_config(
    page_title="Analyse de sentiment par aspect",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Analyse de sentiment par aspect")

st.write(
    "Analyse automatique des avis clients avec détection "
    "des aspects et classification du sentiment."
)

st.divider()


# Saisie de l'avis
st.subheader("Saisir un avis client")

review = st.text_area(
    "Entrez votre avis en anglais :",
    placeholder=(
        "Example: The food is excellent, "
        "but the service is terrible."
    ),
    height=150
)


# Lancement de l'analyse
if st.button("Analyser l'avis", type="primary"):

    if not review.strip():

        st.warning("Veuillez saisir un avis avant de lancer l'analyse.")

    else:

        with st.spinner("Analyse en cours..."):

            try:
                classifier = load_model()
                df = analyze_review(review, classifier)

                st.success("Analyse terminée !")

                # Résultats détaillés
                st.subheader("Résultats de l'analyse")

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                # Résumé par aspect
                st.subheader("Résumé par aspect")

                aspect_df = df[
                    df["Aspect"] != "Aucun aspect détecté"
                ]

                if not aspect_df.empty:

                    summary = (
                        aspect_df
                        .groupby(["Aspect", "Sentiment"])
                        .size()
                        .unstack(fill_value=0)
                    )

                    st.bar_chart(summary)

                    # Indicateurs
                    col1, col2 = st.columns(2)

                    with col1:
                        positive = (
                            aspect_df["Sentiment"] == "Positif"
                        ).sum()

                        st.metric(
                            "Aspects positifs",
                            int(positive)
                        )

                    with col2:
                        negative = (
                            aspect_df["Sentiment"] == "Négatif"
                        ).sum()

                        st.metric(
                            "Aspects négatifs",
                            int(negative)
                        )

                else:

                    st.info(
                        "Aucun aspect n'a été détecté dans cet avis."
                    )

                st.caption(
                    "Le sentiment est évalué séparément sur chaque "
                    "segment. Les segments sont obtenus par découpage "
                    "autour de certains connecteurs d'opposition. "
                    "Cette méthode reste heuristique : si plusieurs "
                    "aspects apparaissent dans un même segment, ils "
                    "peuvent recevoir le même sentiment."
                )

            except Exception as e:

                st.error(
                    f"Une erreur est survenue pendant l'analyse : {e}"
                )
