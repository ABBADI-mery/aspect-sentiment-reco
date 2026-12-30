# Analyse de sentiment par aspect pour améliorer la prédiction des notes

## 1. Présentation du projet

Ce projet étudie l'exploitation des avis clients de restaurants pour améliorer la prédiction des notes.

Une note globale ne permet pas toujours de comprendre ce qu'un client a apprécié ou critiqué. Nous étudions donc quatre aspects présents dans les avis :

- **Qualité** : goût, fraîcheur et qualité des plats.
- **Service** : personnel, accueil et serveurs.
- **Prix** : coût et rapport qualité-prix.
- **Ambiance** : atmosphère, décoration et environnement.

Les informations extraites du texte sont transformées en caractéristiques numériques, puis intégrées dans des modèles de Machine Learning pour prédire les notes des avis.

## 2. Objectifs

- Identifier les aspects mentionnés dans les avis.
- Estimer la polarité du sentiment exprimé.
- Exploiter un modèle Transformer pour la classification des sentiments.
- Construire des caractéristiques de sentiment global et par aspect.
- Comparer plusieurs configurations de prédiction des notes.
- Étudier l'apport des informations textuelles.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| Pandas et NumPy | Traitement des données |
| Scikit-learn | Modèles et évaluation |
| DistilBERT | Classification des sentiments |
| Transformers | Chargement du modèle pré-entraîné |
| LightGBM | Prédiction des notes |
| Matplotlib | Visualisation |
| Streamlit | Interface utilisateur |

## 4. Architecture du projet

```text
aspect-sentiment-reco/
├── app/
│   ├── streamlit_app.py
│   └── pages/
├── data/
│   ├── raw/
│   ├── sample/
│   └── annotated/
├── docs/
├── models/
├── notebooks/
├── results/
│   ├── figures/
│   ├── aspect_detection.txt
│   ├── metrics.csv
│   ├── metrics_temporal.csv
│   ├── metrics_temporal_detailed.csv
│   ├── sentiment_evaluation.csv
│   └── temporal_split_summary.csv
├── scripts/
│   ├── evaluate_aspects.py
│   ├── evaluate_sentiment.py
│   ├── extract_candidates.py
│   └── prepare_gold.py
├── src/
│   ├── aspects.py
│   ├── data_loader.py
│   ├── plot_results.py
│   └── rating_model.py
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Installation

### Prérequis

- Python 3.12
- Git
- Connexion Internet pour télécharger les dépendances et le modèle Transformer lors de leur première utilisation.

### Cloner le dépôt

```bash
git clone https://github.com/ABBADI-mery/aspect-sentiment-reco.git
cd aspect-sentiment-reco
```

### Créer et activer l'environnement virtuel

```bash
python -m venv .venv
```

Sous Windows :

```bash
.venv\Scripts\activate
```

### Installer les dépendances

```bash
pip install -r requirements.txt
```

## 6. Exécution du projet

### 6.1. Expériences de prédiction des notes

Depuis la racine du projet :

```bash
python -m src.rating_model
```

Le programme réalise les expériences de prédiction et enregistre les résultats dans le dossier `results/`.

### 6.2. Génération des graphiques

```bash
python -m src.plot_results
```

Les graphiques sont enregistrés dans `results/figures/`.

### 6.3. Lancement de l'application

```bash
streamlit run app/streamlit_app.py --server.port 8502
```

Ouvrir ensuite :

```text
http://localhost:8502
```

L'application permet de saisir un avis et d'obtenir les aspects détectés ainsi qu'une estimation du sentiment positif ou négatif.

## 7. Méthodologie

Le traitement comprend les étapes suivantes :

1. Préparation et exploration des avis Yelp.
2. Détection des aspects à l'aide d'un dictionnaire de mots-clés.
3. Segmentation des phrases selon certains connecteurs linguistiques.
4. Classification du sentiment avec DistilBERT.
5. Extraction des caractéristiques de sentiment global et par aspect.
6. Intégration de ces caractéristiques dans les modèles de prédiction des notes.
7. Comparaison des résultats avec RMSE et MAE.

### Configurations expérimentales

| Configuration | Description |
|---|---|
| Sans texte | Caractéristiques historiques numériques |
| Sentiment global | Ajout du score de sentiment global |
| Aspects seuls | Utilisation des caractéristiques liées aux quatre aspects |
| Global + aspects | Combinaison du sentiment global et des caractéristiques par aspect |

Deux modèles sont comparés : LightGBM et la régression linéaire.

## 8. Protocole d'évaluation temporelle

L'expérimentation utilise une séparation chronologique des 30 000 avis disponibles :

| Ensemble | Période | Nombre d'avis |
|---|---|---:|
| Historique initial | Jusqu'à 2018 | 21 274 |
| Entraînement | 2019–2020 | 6 011 |
| Test | 2021–2022 | 2 715 |

Les données historiques servent au calcul des moyennes de notes des utilisateurs et des établissements. Les modèles sont entraînés sur les avis de 2019–2020 et évalués sur les avis de 2021–2022.

Cette organisation permet de respecter l'ordre chronologique et d'éviter l'utilisation des notes de la période de test dans les caractéristiques historiques.

## 9. Résultats expérimentaux

### Résultats avec LightGBM

| Configuration | RMSE | MAE |
|---|---:|---:|
| Sans texte | 1.5110 | 1.2368 |
| Sentiment global | 0.7905 | 0.6009 |
| Aspects seuls | 1.0898 | 0.8110 |
| Global + aspects | **0.7536** | **0.5559** |

### Résultats avec régression linéaire

| Configuration | RMSE | MAE |
|---|---:|---:|
| Sans texte | 1.5030 | 1.2538 |
| Sentiment global | 0.8143 | 0.6180 |
| Aspects seuls | 1.1093 | 0.8402 |
| Global + aspects | **0.7841** | **0.5866** |

Une valeur plus faible de RMSE ou de MAE indique une meilleure prédiction.

La configuration combinant le sentiment global et les caractéristiques par aspect obtient les meilleurs résultats parmi les configurations testées.

Avec LightGBM, le RMSE passe de 1.5110 sans texte à 0.7536 avec la combinaison globale et par aspect.

Les résultats proviennent d'une séparation temporelle fixe. Les répétitions effectuées avec différentes graines ont donné les mêmes valeurs ; elles ne constituent donc pas des validations indépendantes.

## 10. Limites

- La détection des aspects repose sur un dictionnaire de mots-clés.
- DistilBERT est un classificateur général de sentiment pré-entraîné sur SST-2, et non un modèle spécialisé en ABSA.
- La segmentation des phrases complexes reste perfectible.
- Les annotations utilisées pour les évaluations des aspects et des sentiments nécessitent une vérification humaine complémentaire.
- L'historique disponible pour certains utilisateurs et établissements est limité.
- Le système réalise une prédiction de notes à partir d'avis textuels ; il ne constitue pas encore un système complet de recommandation de restaurants.

## 11. Perspectives

- Utiliser un modèle spécialisé dans l'analyse de sentiment par aspect.
- Améliorer la détection des aspects avec des méthodes d'apprentissage automatique.
- Constituer un jeu de données annoté et validé manuellement.
- Améliorer le traitement des phrases contenant plusieurs opinions.
- Étudier l'intégration des caractéristiques extraites dans un véritable système de recommandation.

## 12. Auteure et encadrement

**Auteure :** Meryem ABBADI  
**Formation :** Master Intelligence Artificielle  
**Établissement :** Faculté des Sciences et Techniques de Marrakech  
**Université :** Université Cadi Ayyad  
**Encadrante :** Pr. Sara QASSIMI  
**Année universitaire :** 2026–2027

## 13. Dépôt GitHub

[https://github.com/ABBADI-mery/aspect-sentiment-reco](https://github.com/ABBADI-mery/aspect-sentiment-reco)