"""Charger les e-mails et les transformer en nombres (utilisé par main.py et app.py)."""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

# Dossier principal du projet
RACINE = Path(__file__).resolve().parent.parent


def charger_donnees():
    """Texte = sujet + message ; spam = 1, non spam = 0 ; sans doublons."""
    data = pd.read_csv(RACINE / "data" / "enron_spam_data.zip")
    data["texte"] = data["Subject"].fillna("") + " " + data["Message"].fillna("")
    data["spam"] = (data["Spam/Ham"] == "spam").astype(int)
    return data.drop_duplicates(subset="texte")


def preparer():
    """80 % pour apprendre, 20 % pour tester ; 500 mots, 1 si présent, 0 sinon."""
    data = charger_donnees()
    texte_train, texte_test, y_train, y_test = train_test_split(
        data["texte"], data["spam"], test_size=0.2, random_state=0, stratify=data["spam"])
    vect = CountVectorizer(max_features=500, binary=True, stop_words="english")
    x_train = vect.fit_transform(texte_train).toarray()
    x_test = vect.transform(texte_test).toarray()
    return vect, x_train, x_test, y_train.to_numpy(), y_test.to_numpy()
