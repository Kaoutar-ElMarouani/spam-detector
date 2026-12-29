"""Régression logistique avec NumPy."""
import numpy as np


def sigmoid(z):
    """Transforme un score en probabilité (entre 0 et 1)."""
    return 1 / (1 + np.exp(-z))


def descente_de_gradient(x, y, alpha=0.5, n_iterations=500):
    """Apprend les poids w et la constante b. Renvoie aussi l'historique du coût."""
    w = np.zeros(x.shape[1])
    b = 0
    couts = []
    for i in range(n_iterations):
        p = sigmoid(x @ w + b)
        erreur = p - y
        w = w - alpha * (x.T @ erreur) / len(y)
        b = b - alpha * erreur.mean()
        p = np.clip(p, 1e-7, 1 - 1e-7)
        couts.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return w, b, couts
