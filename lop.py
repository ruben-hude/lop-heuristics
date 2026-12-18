"""Briques communes au LOP : instances, objectif, recherches locales et perturbations.

Une solution est une permutation p ; l'objectif, à maximiser, est la somme du
triangle supérieur strict de la matrice réordonnée : sum_{i<j} M[p_i, p_j].
"""
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
INSTANCES_DIR = ROOT / "instances"


def load_instance(path):
    """Charge une matrice carrée d'entiers.

    Format : n sur la première ligne (optionnelle), puis n lignes de n valeurs
    séparées par espaces, virgules ou points-virgules. Les # commencent un commentaire.
    """
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as file:
        for raw_line in file:
            tokens = [t for t in re.split(r"[\s,;]+", raw_line.split("#", 1)[0].strip()) if t]
            if tokens:
                rows.append([int(t) for t in tokens])

    declared_n = None
    if len(rows[0]) == 1:
        declared_n = rows.pop(0)[0]

    n = len(rows)
    if any(len(row) != n for row in rows):
        raise ValueError(f"La matrice de {path} n'est pas carrée.")
    if declared_n is not None and declared_n != n:
        raise ValueError(f"{path} : dimension annoncée {declared_n}, lignes lues {n}.")
    return np.array(rows, dtype=np.int64)


def objective(M, perm):
    return int(np.triu(M[np.ix_(perm, perm)], k=1).sum())


def local_search_adjacent(M, perm, current_val):
    """Échange les éléments voisins tant que cela améliore l'objectif."""
    n = len(perm)
    perm = perm.copy()
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            u, v = perm[i], perm[i + 1]
            delta = M[v, u] - M[u, v]
            if delta > 0:
                perm[i], perm[i + 1] = v, u
                current_val += delta
                improved = True
    return perm, current_val


def local_search_insert(M, perm, rng):
    """Déplace chaque élément à sa meilleure position tant qu'un déplacement améliore l'objectif."""
    n = len(perm)
    Ml = M.tolist()
    p = [int(x) for x in perm]
    improved = True
    while improved:
        improved = False
        for i in rng.permutation(n).tolist():
            x = p[i]
            best_gain, best_j = 0, i
            gain = 0
            for j in range(i + 1, n):
                y = p[j]
                gain += Ml[y][x] - Ml[x][y]
                if gain > best_gain:
                    best_gain, best_j = gain, j
            gain = 0
            for j in range(i - 1, -1, -1):
                y = p[j]
                gain += Ml[x][y] - Ml[y][x]
                if gain > best_gain:
                    best_gain, best_j = gain, j
            if best_j != i:
                p.pop(i)
                p.insert(best_j, x)
                improved = True
    return np.array(p, dtype=np.int64)


def perturb_swap(perm, k, rng):
    new_perm = perm.copy()
    n = len(new_perm)
    for _ in range(k):
        i, j = rng.choice(n, size=2, replace=False)
        new_perm[i], new_perm[j] = new_perm[j], new_perm[i]
    return new_perm


def perturb_insert(perm, k, rng):
    new_perm = perm.copy()
    n = len(new_perm)
    for _ in range(k):
        i, j = rng.choice(n, size=2, replace=False)
        elem = new_perm[i]
        new_perm = np.insert(np.delete(new_perm, i), j, elem)
    return new_perm


def perturb_circulaire(perm, k, rng):
    new_perm = perm.copy()
    n = len(new_perm)
    for _ in range(k):
        i = rng.integers(1, n)
        new_perm = np.concatenate((new_perm[i:], new_perm[:i]))
    return new_perm
