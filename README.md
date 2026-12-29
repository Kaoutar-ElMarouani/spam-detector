# 📧 Détecteur de spam

Application web qui dit si un e-mail en anglais est un **spam** ou non, avec la probabilité.
La régression logistique est programmée **à la main avec NumPy**, et entraînée sur le corpus Enron-Spam (environ 30 000 e-mails).

## Aperçu
| E-mail détecté comme spam | E-mail normal |
|---|---|
| ![Spam](images/app_spam.png) | ![Non spam](images/app_non_spam.png) |

## Lancer l'application
Il faut [Python](https://www.python.org/downloads/) 3.11 ou plus récent (sous Windows, cocher « Add Python to PATH »).

1. Télécharger le projet : bouton vert **Code** → **Download ZIP**, puis décompresser.
2. Ouvrir un terminal dans le dossier `spam-detector` (celui qui contient ce fichier).
3. Installer les bibliothèques :
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Lancer l'application :
   ```bash
   python -m streamlit run src/app.py
   ```
5. Le navigateur s'ouvre sur `http://localhost:8501`. Le premier entraînement peut prendre environ une minute.

Pour arrêter : `Ctrl + C` dans le terminal. Sous macOS ou Linux, écrire `python3` au lieu de `python`.

Pour afficher les scores dans le terminal et recréer les graphiques :
```bash
python src/main.py
```

## Fonctionnement
1. **Nettoyage** : réunion du sujet et du message, suppression des doublons.
2. **Séparation** : 80 % pour apprendre, 20 % pour tester.
3. **Texte → nombres** : pour 500 mots, 1 si le mot est présent, 0 sinon.
4. **Apprentissage** : sigmoïde et descente de gradient (α = 0,5, 500 itérations).
5. **Décision** : spam si la probabilité atteint 50 %.

## Résultats (jeu de test)
| Exactitude | Précision | Rappel | F1 |
|---|---|---|---|
| 96,1 % | 93,5 % | 98,7 % | 96,0 % |

Sur le jeu de test, 37 spams sont passés et 201 e-mails normaux ont été classés spam.

![Matrice de confusion](images/matrice_confusion.png)
![Courbe d'apprentissage](images/courbe_apprentissage.png)
![Prédit vs réel](images/predit_vs_reel.png)

## Les fichiers
| Fichier | Rôle |
|---|---|
| `src/preparation.py` | Charge, nettoie et transforme les e-mails en nombres |
| `src/modele.py` | Sigmoïde et descente de gradient |
| `src/main.py` | Entraîne, évalue, crée les graphiques, teste un e-mail |
| `src/app.py` | Application web Streamlit |
| `notebooks/analyse_spam.ipynb` | Analyse étape par étape |
| `data/` | Le jeu de données |
| `images/` | Captures et graphiques |
| `requirements.txt` | Bibliothèques à installer |

## Limites
Les e-mails sont anciens, en anglais et viennent surtout d'une seule entreprise : les scores seraient probablement plus faibles sur une autre messagerie.

## Pistes d'amélioration
- Accepter les e-mails en français.
- Comparer avec un autre modèle (Naive Bayes).
