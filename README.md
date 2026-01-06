# 🏆 CAN 2025 Winner Prediction

Système de Machine Learning pour prédire le vainqueur de la Coupe d'Afrique des Nations 2025 (Maroc).

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![ML](https://img.shields.io/badge/Machine%20Learning-3%20Models-green.svg)
![Teams](https://img.shields.io/badge/Teams-27%20Qualified-orange.svg)

## 🎯 Aperçu

Ce projet utilise **3 modèles de Machine Learning** en mode "Ensemble" pour prédire quelle équipe africaine remportera la CAN 2025:

| Modèle | Description |
|--------|-------------|
| 🌲 Random Forest | Ensemble de 200 arbres de décision |
| 🚀 Gradient Boosting | 150 estimateurs séquentiels |
| 🧠 Neural Network | MLP (64→32→16 neurones) |

---

## ⚡ Exécution Rapide

```bash
# Exécuter le système complet
python main.py
```

Cette commande:
1. Charge les données des 27 équipes qualifiées
2. Entraîne les 3 modèles de prédiction
3. Génère les prédictions et le dashboard
4. Sauvegarde les résultats dans `/outputs/`

---

## 📁 Structure du Projet

```
CAN_Winner_prediction/
├── main.py                    # 🚀 Point d'entrée principal
├── data/
│   ├── raw/                   # Données Kaggle brutes
│   │   ├── results.csv
│   │   ├── goalscorers.csv
│   │   ├── shootouts.csv
│   │   ├── results.csv
│   │   ├── goalscorers.csv
│   │   ├── shootouts.csv
│   │   └── former_names.csv
│   └── external/              # Données externes
│       └── fifa_rankings.csv  # Classements FIFA historiques (1992-2024)
│   └── processed/             # Données nettoyées
│       ├── african_results.csv
│       ├── african_goalscorers.csv
│       └── african_teams.csv
├── src/
│   ├── can_2025_teams.py      # Liste des 27 équipes
│   ├── data_pipeline.py       # Pipeline de traitement
│   ├── data_scraper.py        # Chargement des données
│   ├── preprocessing.py       # Nettoyage
│   ├── features.py            # Feature engineering
│   ├── models.py              # 3 modèles ML
│   └── visualization.py       # Dashboard & graphiques
├── outputs/                   # Résultats générés
│   ├── full_dashboard.png
│   ├── predictions.png
│   ├── model_comparison.png
│   └── predictions.csv

└── requirements.txt
```

---

## 🚀 Installation

### 1. Cloner le projet
```bash
git clone <repository-url>
cd CAN_Winner_prediction
```

### 2. Créer l'environnement virtuel
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4. Télécharger les données
```bash
# Cloner le dataset international football results
git clone https://github.com/Mamadoulaminedabo/international_results.git temp_data
cp temp_data/*.csv data/raw/
rm -rf temp_data
```

Ou télécharger manuellement depuis [international_results](https://github.com/Mamadoulaminedabo/international_results) et placer les fichiers dans `data/raw/`.

---

## 📊 Utilisation

### Option 1: Script Principal (Recommandé)
```bash
python main.py
```

### Option 2: Pipeline de Données Seul
```bash
python src/data_pipeline.py
```

### Option 3: Utilisation en Python
```python
from src.models import CAN2025Predictor

# Initialiser
predictor = CAN2025Predictor()

# Charger les données
predictor.load_data()

# Entraîner les 3 modèles
predictor.train_all_models()

# Générer les prédictions
predictions = predictor.predict()
print(predictions)

# Simuler un match
result = predictor.simulate_match("Morocco", "Senegal")
print(result)
```



---

## 🏟️ 27 Équipes Qualifiées CAN 2025

| Groupe | Équipes |
|--------|---------|
| **Favoris** | 🇸🇳 Sénégal, 🇨🇮 Côte d'Ivoire, 🇲🇦 Maroc, 🇳🇬 Nigeria, 🇩🇿 Algérie |
| **Outsiders** | 🇪🇬 Égypte, 🇨🇲 Cameroun, 🇹🇳 Tunisie, 🇲🇱 Mali, 🇿🇦 Afrique du Sud |
| **Autres** | Burkina Faso, RD Congo, Ghana, Guinée, Gabon, Ouganda, Zambie, Zimbabwe, Mozambique, Guinée Équatoriale, Bénin, Comores, Mauritanie, Tanzanie, Soudan, Soudan du Sud, Liberia, Botswana |

---

## 📈 Résultats

Après exécution, les fichiers sont générés dans `/outputs/`:

| Fichier | Description |
|---------|-------------|
| `full_dashboard.png` | Dashboard complet avec tous les graphiques |
| `predictions.png` | Top 15 des prédictions |
| `model_comparison.png` | Comparaison des 3 modèles |
| `team_radar.png` | Radar des top 5 équipes |
| `feature_importance.png` | Importance des caractéristiques |
| `predictions.csv` | Données complètes en CSV |

---

## 🔬 Features Utilisées

- **FIFA Ranking** - Classement mondial actuel
- **Win Rate** - Taux de victoire récent
- **Form** - Forme sur les 5 derniers matchs
- **Points/Game** - Points moyens par match
- **Goals/Game** - Buts marqués par match
- **Clean Sheets** - Matchs sans but encaissé
- **CAN History** - Titres et podiums historiques

---

## 📋 Prérequis

- Python 3.8+
- pandas, numpy, scikit-learn
- matplotlib, seaborn
- xgboost (optionnel, améliore les performances)

---

## 📜 Licence

MIT License

## 👨‍💻 Auteur

**Lamine**
