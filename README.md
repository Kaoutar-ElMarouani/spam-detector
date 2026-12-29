# Détection de spam

Régression logistique programmée avec NumPy, sur les e-mails Enron (en anglais).

## Structure
```
data/        dataset (à télécharger)
images/      graphiques
notebooks/   analyse étape par étape
src/         modele.py (le modèle) et main.py (le programme)
```

## Résultats (test, 20 %)
Exactitude 96,1 % · Précision 93,5 % · Rappel 98,7 % · F1 96,0 %

## Lancer
1. `pip install -r requirements.txt`
2. Placer `enron_spam_data.zip` dans `data/`
3. `python src/main.py`

Notebook : `notebooks/analyse_spam.ipynb`

![Courbe d'apprentissage](images/courbe_apprentissage.png)
![Prédit vs réel](images/predit_vs_reel.png)
![Matrice de confusion](images/matrice_confusion.png)
