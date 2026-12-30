# Analyse de sentiment par aspect pour améliorer la prédiction des notes

## 1. Présentation du projet

Ce projet porte sur l'analyse de sentiment par aspect (*Aspect-Based Sentiment Analysis – ABSA*) appliquée aux avis clients de restaurants.

Une note globale ne permet pas toujours de comprendre ce qu'un client a réellement apprécié ou critiqué. L'objectif est donc d'identifier les différents aspects mentionnés dans un avis et d'associer à chacun un sentiment positif ou négatif.

Les quatre aspects étudiés sont :

- **Qualité** : qualité des plats, goût, fraîcheur et nourriture.
- **Service** : personnel, serveurs et accueil.
- **Prix** : coût, tarifs et rapport qualité-prix.
- **Ambiance** : atmosphère, décoration, musique et environnement.

Les sentiments extraits sont ensuite intégrés dans des modèles de Machine Learning afin d'étudier leur contribution à la prédiction des notes des restaurants.

## 2. Objectifs

- Identifier les aspects présents dans les avis clients.
- Détecter le sentiment associé à chaque aspect.
- Exploiter un modèle Transformer pour la classification des sentiments.
- Intégrer les caractéristiques textuelles dans un modèle de prédiction des notes.
- Comparer plusieurs configurations expérimentales.
- Évaluer l'apport de l'analyse de sentiment par rapport à une approche sans texte.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| Pandas et NumPy | Traitement des données |
| Scikit-learn | Évaluation et modèles ML |
| DistilBERT | Classification des sentiments |
| Transformers | Utilisation du modèle pré-entraîné |
| LightGBM | Prédiction des notes |
| Matplotlib | Visualisation des résultats |
| Streamlit | Interface utilisateur |

## 4. Architecture du projet

```text
aspect-sentiment-reco/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   ├── sample/
│   │   ├── restaurants.csv
│   │   ├── reviews_sample.csv
│   │   └── review_features.csv
│   └── annotated/
│
├── notebooks/
│
├── src/
│   ├── aspects.py
│   ├── data_loader.py
│   ├── rating_model.py
│   └── plot_results.py
│
├── scripts/
│   ├── extract_candidates.py
│   ├── evaluate_aspects.py
│   ├── evaluate_sentiment.py
│   └── __init__.py
│
├── results/
│   ├── aspect_detection.txt
│   ├── metrics.csv
│   ├── metrics_detailed.csv
│   ├── sentiment_evaluation.csv
│   └── figures/
│
├── docs/
│   └── article/
│       └── screenshots/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Installation

### Prérequis

- Python 3.12
- Git
- Connexion Internet lors du premier téléchargement du modèle Transformer.

### Cloner le dépôt

```bash
git clone https://github.com/ABBADI-mery/aspect-sentiment-reco.git
cd aspect-sentiment-reco
```

### Créer un environnement virtuel

```bash
python -m venv .venv
```

### Activer l'environnement sous Windows

```bash
.venv\Scripts\activate
```

### Installer les dépendances

```bash
pip install -r requirements.txt
```

## 6. Exécution du projet

### 6.1. Lancer l'analyse et l'évaluation

Depuis la racine du projet :

```bash
python -m src.rating_model
```

Ce programme réalise les expériences de prédiction des notes et enregistre les résultats dans le dossier `results/`.

### 6.2. Générer les graphiques

```bash
python -m src.plot_results
```

Les graphiques sont enregistrés dans :

```text
results/figures/
```

### 6.3. Lancer l'interface Streamlit

```bash
streamlit run app/streamlit_app.py --server.port 8502
```

Puis ouvrir :

http://localhost:8502

L'interface permet de saisir un avis client et d'afficher les aspects détectés, les sentiments associés et les scores de confiance du classificateur.

## 7. Méthodologie expérimentale

Le projet repose sur plusieurs étapes :

1. Préparation et exploration des avis clients.
2. Détection des aspects à l'aide d'un dictionnaire de mots-clés.
3. Segmentation des phrases, notamment autour de connecteurs d'opposition.
4. Classification du sentiment à l'aide de DistilBERT.
5. Extraction des caractéristiques de sentiment par aspect.
6. Intégration des caractéristiques dans les modèles de prédiction des notes.
7. Comparaison des performances expérimentales.

### Configurations comparées

| Configuration | Description |
|---|---|
| 1. Sans texte | Prédiction à partir des caractéristiques numériques |
| 2. Sentiment global | Ajout du sentiment global de l'avis |
| 3. Sentiments par aspect | Utilisation des sentiments des quatre aspects |
| 4. Global + aspects | Combinaison du sentiment global et des sentiments par aspect |

Deux modèles de prédiction sont comparés : **LightGBM** et **Régression linéaire**.

## 8. Résultats expérimentaux

Les résultats moyens obtenus sur trois exécutions sont présentés ci-dessous.

### Résultats avec LightGBM

| Configuration | RMSE | MAE |
|---|---:|---:|
| Sans texte | 1.3789 | 1.1512 |
| Sentiment global | 0.7646 | 0.5937 |
| Sentiments par aspect | 1.0288 | 0.8019 |
| Global + aspects | **0.7527** | **0.5822** |

### Résultats avec Régression linéaire

| Configuration | RMSE | MAE |
|---|---:|---:|
| Sans texte | 1.3712 | 1.1380 |
| Sentiment global | 0.8453 | 0.6795 |
| Sentiments par aspect | 1.0607 | 0.8265 |
| Global + aspects | 0.8111 | 0.6457 |

Les métriques utilisées sont :

- **RMSE** : mesure l'erreur quadratique moyenne, avec une pénalisation plus importante des grandes erreurs.
- **MAE** : mesure l'erreur absolue moyenne.

Une valeur plus faible indique une meilleure performance.

La configuration combinant le sentiment global et les sentiments par aspect obtient les meilleurs résultats parmi les configurations testées avec les deux modèles.

## 9. Évaluation de la détection des aspects et des sentiments

L'évaluation de la détection des aspects sur un ensemble de 100 phrases annotées donne une accuracy de **82 %**.

La détection des aspects par mots-clés obtient un score de **91 %** sur l'évaluation réalisée.

Pour la classification des sentiments, l'évaluation sur 91 phrases donne :

- Accuracy : 96,7 %.
- F1-score macro : 0,96.
- F1-score pondéré : 0,97.

Ces résultats doivent être interprétés en tenant compte de la taille limitée des ensembles d'évaluation.

## 10. Limites du projet

Le projet présente certaines limites :

- La détection des aspects repose sur un dictionnaire de mots-clés.
- Le modèle DistilBERT utilisé est un classificateur général de sentiment pré-entraîné sur SST-2, et non un modèle ABSA spécialisé.
- La segmentation des phrases complexes reste perfectible.
- Plusieurs aspects présents dans une même proposition peuvent recevoir le même sentiment.
- Les ensembles d'évaluation annotés restent de taille limitée.

## 11. Perspectives

Plusieurs améliorations sont envisageables :

- Utiliser un modèle Transformer spécialisé dans l'analyse de sentiment par aspect.
- Améliorer la détection des aspects avec des méthodes d'extraction sémantique.
- Mieux traiter les phrases contenant plusieurs opinions.
- Étendre l'évaluation à un ensemble de données annotées plus important.
- Étudier l'intégration des informations temporelles et des préférences des utilisateurs dans un véritable système de recommandation.

## 12. Auteure et encadrement

**Auteure :** Meryem ABBADI  
**Formation :** Master Intelligence Artificielle  
**Établissement :** Faculté des Sciences et Techniques de Marrakech  
**Université :** Université Cadi Ayyad  
**Encadrante :** Pr. Sara QASSIMI  
**Année universitaire :** 2026–2027

## 13. Dépôt GitHub

[https://github.com/ABBADI-mery/aspect-sentiment-reco](https://github.com/ABBADI-mery/aspect-sentiment-reco)

