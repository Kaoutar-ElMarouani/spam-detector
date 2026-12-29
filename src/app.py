from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

from modele import sigmoid, descente_de_gradient


# Entraîne le modèle une seule fois (mêmes réglages que main.py)
@st.cache_resource(show_spinner="Entraînement du modèle...")
def entrainer():
    chemin = Path(__file__).resolve().parent.parent / "data" / "enron_spam_data.zip"
    data = pd.read_csv(chemin)
    data["texte"] = data["Subject"].fillna("") + " " + data["Message"].fillna("")
    data["spam"] = (data["Spam/Ham"] == "spam").astype(int)
    data = data.drop_duplicates(subset="texte")
    texte, _, y, _ = train_test_split(
        data["texte"], data["spam"], test_size=0.2, random_state=0, stratify=data["spam"])
    vect = CountVectorizer(max_features=500, binary=True, stop_words="english")
    x = vect.fit_transform(texte).toarray()
    w, b, _ = descente_de_gradient(x, y.to_numpy())
    return vect, w, b


# Saisie de l'e-mail
st.caption("Analyse d'e-mails en anglais · régression logistique")
email = st.text_area("E-mail à vérifier", height=180)

# Analyse : verdict, probabilité et mots qui ont pesé
if st.button("Vérifier", type="primary") and email.strip():
    vect, w, b = entrainer()
    x = vect.transform([email]).toarray()[0]
    p = sigmoid(x @ w + b)

    if not x.any():
        st.warning("Aucun mot connu du modèle : impossible de conclure. Écris en anglais.")
        st.stop()

    gauche, droite = st.columns(2)
    gauche.metric("Verdict", "Spam" if p >= 0.5 else "Non spam")
    droite.metric("Probabilité de spam", f"{p:.0%}")
    st.progress(float(p))

    mots = vect.get_feature_names_out()
    presents = sorted([(w[i], mots[i]) for i in x.nonzero()[0]], key=lambda c: -abs(c[0]))[:8]
    st.write("Mots qui ont le plus pesé :")
    st.dataframe(pd.DataFrame(
        [(m, "spam" if poids > 0 else "non spam") for poids, m in presents],
        columns=["mot", "pousse vers"]), hide_index=True)
