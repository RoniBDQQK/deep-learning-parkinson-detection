# Deep Learning — Détection de la maladie de Parkinson (signaux vocaux)

## Objectif
Détecter la maladie de Parkinson (PD) à partir de **caractéristiques vocales pré-extraites**
(jitter, shimmer, HNR, MDVP, etc.) via une **classification binaire** :
- `status = 1` : patient atteint de Parkinson
- `status = 0` : sujet sain

Le projet compare :
1) un modèle classique **SVM (RBF)** (baseline de référence),
2) un modèle **Deep Learning (MLP)** léger.

---

## Contexte
La maladie de Parkinson peut altérer la production de la parole. Des mesures acoustiques
permettent de capturer des irrégularités (fréquence, amplitude, bruit) utiles à une détection
automatique non invasive.

Sujet de projet (cours Deep Learning) : construire une alternative Deep Learning légère à une
approche SVM. :contentReference[oaicite:3]{index=3}

---

## Données
Dataset recommandé : **UCI Machine Learning Repository — Parkinson’s Dataset** (≈ 200 échantillons, 23 variables). :contentReference[oaicite:4]{index=4}  
Dans nos expérimentations, les données sont fournies dans l’archive `parkinsons.zip` et chargées depuis `parkinsons.data`.

Prétraitement réalisé :
- suppression de la colonne d’identification `name`,
- suppression des variables fortement corrélées (corrélation > 0.95),
- standardisation (`StandardScaler`),
- split Train/Test : 80% / 20% (random_state=42),
- PCA réalisée à titre exploratoire.

---

## Méthodologie

### 1) Baseline SVM (RBF)
- Optimisation de `C` et `gamma` via `GridSearchCV` (CV=5)
- Modèle final : `C = 100`, `gamma = 0.1` :contentReference[oaicite:5]{index=5}

### 2) Deep Learning : MLP (PyTorch)
Réseau MLP léger :
- 2 couches cachées (ReLU)
- BatchNorm + Dropout (régularisation)
- sortie sigmoïde (probabilité Parkinson)
- loss : Binary Cross-Entropy
- optimiseur : Adam
- entraînement : 200 epochs :contentReference[oaicite:6]{index=6} :contentReference[oaicite:7]{index=7}

---

## Résultats (sur le jeu de test)
Selon le rapport :
- **SVM (RBF)** : Accuracy ≈ **97.4%**, AUC ≈ **0.978**, Recall(PD) = **1.00** :contentReference[oaicite:8]{index=8}
- **MLP (Deep Learning)** : Accuracy ≈ **94.9%**, AUC ≈ **0.969**, Recall(PD) = **1.00** :contentReference[oaicite:9]{index=9}

Conclusion : les deux approches sont très performantes, mais le **SVM** reste légèrement
supérieur sur ce dataset (petite taille + features déjà très informatives). :contentReference[oaicite:10]{index=10}

---

## Structure du projet