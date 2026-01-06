# Rapport de Projet : Prédiction Vainqueur CAN 2025

## 1. Introduction
Ce projet vise à prédire le vainqueur de la Coupe d'Afrique des Nations 2025 au Maroc en utilisant des techniques avancées de Machine Learning. Le système analyse plus de 100 ans de données historiques pour évaluer les chances de chaque équipe qualifiée.

## 2. Pipeline de Données

### 2.1 Sources de Données
Les données sont automatiquement récupérées depuis le repository GitHub `Mamadoulaminedabo/international_results` mais je les ai forké a partir de ce repository: martj42/international_results.

| Fichier | Description | Période | Nombre d'entrées |
|---------|-------------|---------|------------------|
| `results.csv` | Résultats des matchs internationaux | 1872 - 2025 | ~49,000 matchs |
| `shootouts.csv` | Historique des tirs au but | 1967 - 2025 | ~660 séances |
| `fifa_rankings.csv` | Classements historiques FIFA | 1992 - 2024 | Détaillé |

### 2.2 Nettoyage et Préparation
Pour assurer l'intégrité du modèle et éviter toute "triche" (data leakage) :
- **Séparation Temporelle Stricte** : Toutes les données ultérieures au **1er Janvier 2025** sont exclues de l'entraînement.
- **Filtrage** : Conservation unique des matchs impliquant au moins une des 27 équipes qualifiées pour la CAN 2025.
- **Normalisation** : Les noms d'équipes sont standardisés (ex: "Côte d'Ivoire" -> "Ivory Coast").

## 3. Ingénierie des Fonctionnalités (Feature Engineering)

Pour chaque équipe, le modèle construit un profil détaillé basé sur 33 indicateurs clés :

### 3.1 Performance Récente
- **Forme** : Moyenne pondérée des 5 et 10 derniers matchs (victoire=1, nul=0.5, défaite=0).
- **Statistiques de match** : Buts marqués/encaissés, clean sheets, taux de victoire.

### 3.2 Historique CAN
- Nombre de titres remportés
- Nombre de finales et de 3èmes places.
- Score d'expérience global en CAN.

### 3.3 Classement FIFA
- Rang mondial et rang africain.
- Points FIFA et position relative (Top 5 / Top 10 Afrique).

### 3.4 **Nouveau : Tirs au But**
Intégration des données de `shootouts.csv` pour évaluer la force mentale :
- Taux de réussite aux tirs au but.
- Expérience dans cet exercice (nombre de séances disputées).

## 4. Modélisation

Une approche "Ensemble" combinant 3 modèles distincts a été retenue pour maximiser la robustesse :

| Modèle | Type | Force |
|--------|------|-------|
| **Random Forest** | Arbres de décision | Robuste au bruit, gère bien les relations non-linéaires. |
| **XGBoost** | Gradient Boosting | Très performant sur les données tabulaires, capture les subtilités. |
| **Neural Network** | Deep Learning (MLP) | Capable de modéliser des interactions complexes entre variables. |

### 4.2 Validation et Régularisation (Lutte contre l'Overfitting)
Un mécanisme strict a été mis en place pour empêcher les modèles d'apprendre "par cœur" l'historique :
*   **Limitation de la profondeur** : Les arbres décisionnels sont bridés (max_depth=4) pour éviter la mémorisation de cas spécifiques.
*   **Pénalités** : Augmentation du paramètre `alpha` (0.1) sur le réseau de neurones.
*   **Apprentissage lent** : Réduction du `learning_rate` (0.05) pour une généralisation plus progressive.

**Résultat** : L'écart (Gap) entre le score d'entraînement et de validation a été **réduit de 33% à 18%**, garantissant des prédictions plus honnêtes et réalistes.

## 5. Prédictions et Résultats

### 5.1 Top 5 Favoris (Probabilités)
Sur la base de l'ensemble des 3 modèles :

1. **Sénégal** : **6.3%**
2. **Égypte** : **6.3%**
3. **Côte d'Ivoire** : **6.2%**
4. **Algérie** : **6.1%**
5. **Maroc** : **6.1%**

*Note : Les probabilités sont très serrées, reflétant une compétition extrêmement ouverte.*

### 5.2 Facteurs Déterminants (Importance des Features)
Les éléments qui influencent le plus la décision du modèle :
1. **Points et Rang FIFA** (25.8% impact cumulé)
2. **Rang Africain** (7.5%)
3. **Différence de buts** (5.2%)
4. **Taux de victoire** (4.9%)

## 6. Visualisation

### 6.1 Tableau de Bord (Dashboard)
Interface utilisateur (`validation_dashboard.html`) entièrement repensée pour une expérience professionnelle :
*   **UI Moderne** : Thème clair (Light Data Theme) avec animations fluides.
*   **Navigation par Onglets** : Bascule instantanée entre le tableau principal (Bracket) et la galerie de visualisations.
*   **Section Intelligence des Données** : Affiche en temps réel le volume de données (48k+ matchs), les sources et les indicateurs clés.
*   **Galerie Automatisée** : Intègre dynamiquement les graphiques générés (`predictions.png`, matrices de confusion, etc.).

## 7. Conclusion
Le système offre une prédiction fiable et "honnête" (sans fuite de données futures). L'ajout des statistiques de tirs au but a affiné la précision pour les phases à élimination directe. Le trio de tête (Sénégal, Égypte, Côte d'Ivoire) se détache légèrement, mais le modèle identifie clairement la CAN 2025 comme un tournoi hautement imprévisible.
