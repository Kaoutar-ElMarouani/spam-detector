"""Application web : python -m streamlit run src/app.py"""
import streamlit as st

from modele import sigmoid, descente_de_gradient
from preparation import preparer


# Entraîner le modèle une seule fois, puis le garder en mémoire
@st.cache_resource(show_spinner="Entraînement du modèle...")
def entrainer():
    vect, x_train, _, y_train, _ = preparer()
    w, b, _ = descente_de_gradient(x_train, y_train)
    return vect, w, b


# 1. Le titre
st.title("📧 Détecteur de spam")
st.write("Colle un e-mail en anglais, puis clique sur **Vérifier**.")
vect, w, b = entrainer()

# 2. La saisie
email = st.text_area("E-mail", height=180)

# 3. Le résultat
if st.button("Vérifier", type="primary"):
    x = vect.transform([email]).toarray()[0]  # texte -> 500 nombres (0 ou 1)

    if not x.any():
        st.warning("Aucun mot connu : écris un e-mail en anglais.")
    else:
        p = sigmoid(x @ w + b)  # probabilité de spam, entre 0 et 1
        if p >= 0.5:
            st.error(f"🚫 SPAM (probabilité : {p:.0%})")
        else:
            st.success(f"✅ Non spam (probabilité de spam : {p:.0%})")
