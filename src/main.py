# Bibliothèques : calculs, données, graphiques et outils de machine learning
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

from modele import sigmoid, descente_de_gradient

# Dossier principal du projet, pour trouver data/ et images/
RACINE = Path(__file__).resolve().parent.parent

# 1. Charger les e-mails
data = pd.read_csv(RACINE / "data" / "enron_spam_data.zip")

# 2. Nettoyer : texte = sujet + message ; spam = 1, non spam = 0
data["texte"] = data["Subject"].fillna("") + " " + data["Message"].fillna("")
data["spam"] = (data["Spam/Ham"] == "spam").astype(int)
data = data.drop_duplicates(subset="texte")

# 3. Séparer : 80 % pour apprendre, 20 % pour tester
texte_train, texte_test, y_train, y_test = train_test_split(
    data["texte"], data["spam"], test_size=0.2, random_state=0, stratify=data["spam"])

# 4. Texte -> nombres : 500 mots, 1 si le mot est présent, 0 sinon
vect = CountVectorizer(max_features=500, binary=True, stop_words="english")
x_train = vect.fit_transform(texte_train).toarray()
x_test = vect.transform(texte_test).toarray()


# 5. Entraîner le modèle
w, b, couts = descente_de_gradient(x_train, y_train.to_numpy())

# 6. Prédire et évaluer
# Probabilité de spam pour chaque e-mail de test ; spam si elle atteint 0,5
proba = sigmoid(x_test @ w + b)
y_pred = (proba >= 0.5).astype(int)

# Scores : qualité des prédictions
print("Exactitude :", round(accuracy_score(y_test, y_pred), 3))
print("Précision  :", round(precision_score(y_test, y_pred), 3))
print("Rappel     :", round(recall_score(y_test, y_pred), 3))
print("F1         :", round(f1_score(y_test, y_pred), 3))

# 7. Images
# Créer le dossier images s'il n'existe pas
(RACINE / "images").mkdir(exist_ok=True)

# Courbe d'apprentissage : le coût doit diminuer
plt.plot(couts)
plt.xlabel("itération")
plt.ylabel("coût")
plt.title("Courbe d'apprentissage")
plt.savefig(RACINE / "images" / "courbe_apprentissage.png")
plt.close()

# Matrice de confusion : bonnes réponses et erreurs
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["non spam", "spam"], cmap="Blues")
plt.savefig(RACINE / "images" / "matrice_confusion.png")
plt.close()

# Prédit vs réel : couleur = réel, position = probabilité prédite
plt.hist([proba[y_test == 0], proba[y_test == 1]], bins=20, label=["réel : non spam", "réel : spam"])
plt.axvline(0.5, color="black", linestyle="--", label="seuil 0,5")
plt.yscale("log")
plt.xlabel("probabilité de spam prédite")
plt.ylabel("nombre d'e-mails (échelle log)")
plt.title("Prédit vs réel")
plt.legend()
plt.savefig(RACINE / "images" / "predit_vs_reel.png")
plt.close()

# 8. Tester un nouvel e-mail
email = input("\nÉcris un e-mail en anglais : ")
x_email = vect.transform([email]).toarray()
p = sigmoid(x_email @ w + b)[0]
print("Probabilité de spam :", round(p, 2))
print("Résultat :", "SPAM" if p >= 0.5 else "non spam")


