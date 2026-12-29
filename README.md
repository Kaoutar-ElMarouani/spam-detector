# Détection de spam dans les e-mails

Classifieur **spam / non spam** basé sur une régression logistique programmée avec NumPy, entraînée sur le corpus Enron-Spam (environ 30 000 e-mails en anglais).

## Résultats (jeu de test, 20 %)
| Exactitude | Précision | Rappel | F1 |
|---|---|---|---|
| 96,1 % | 93,5 % | 98,7 % | 96,0 % |

## Fonctionnement
1. Nettoyage : réunion du sujet et du message, suppression des doublons
2. Séparation : 80 % apprentissage, 20 % test
3. Représentation : présence ou absence de 500 mots
4. Modèle : sigmoïde et descente de gradient (α = 0,5, 500 itérations)
5. Évaluation : scores et matrice de confusion

L’application affiche le verdict, la probabilité et les mots qui ont le plus pesé.

## Installation
```bash
pip install -r requirements.txt
```
Placer `enron_spam_data.zip` dans `data/`.

## Utilisation
```bash
python src/main.py        # entraînement, scores et graphiques
streamlit run src/app.py  # application web
```

## Graphiques
![Courbe d'apprentissage](images/courbe_apprentissage.png)
![Matrice de confusion](images/matrice_confusion.png)
![Prédit vs réel](images/predit_vs_reel.png)

## Structure
```
data/        dataset (non versionné)
images/      graphiques
notebooks/   analyse étape par étape
src/         modele.py, main.py, app.py
```

## Limites
E-mails anciens, en anglais, issus surtout d’une seule entreprise : les scores seraient probablement plus faibles sur d’autres messageries.
