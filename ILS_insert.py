import numpy as np
import time
import matplotlib.pyplot as plt

# 1. Chargement de l'instance
M = np.loadtxt("Projet LOP/instances/groupe_A/instance_001.txt", skiprows=1, dtype=int)

# 2. Fonction objectif (somme du triangle supérieur strict)
def objective_function(M, permutation):
    M_perm = M[np.ix_(permutation, permutation)]
    return int(np.triu(M_perm, k=1).sum())

# 3. Solution initiale aléatoire
def initial_solution(M):
    return np.random.permutation(M.shape[0])

# 4. Recherche locale : échanges d'éléments voisins (adjacents)
def local_search(M, perm, current_val):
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

#on va définir comment le mouvement "Insert" doit agir
def insert(permutation, i, j):
    voisin = permutation.copy()

    #On retire l'élément à la position i
    element = voisin[i]
    voisin = np.delete(voisin, i)

    #On insère cet élément i à la position j et le reste de l'ordre est décaler d'un cran mais reste inchangé
    voisin = np.insert(voisin, j, element)

    return voisin

def perturbation(permutation, k):
    new_perm = permutation.copy()
    n = len(new_perm)
    for _ in range(k):
        i, j = np.random.choice(n, size=2, replace=False)
        new_perm = insert(new_perm, i, j)
    return new_perm

# 6. Boucle principale ILS (modifiée pour sauvegarder l'historique)
def ils(M, max_iter, k_perturb):
    current_perm = initial_solution(M)
    current_val = objective_function(M, current_perm)
    current_perm, current_val = local_search(M, current_perm, current_val)

    best_perm = current_perm.copy()
    best_val = current_val

    # Listes pour stocker l'historique des scores
    historique_best = [best_val]
    historique_cand = [current_val]

    for it in range(max_iter):
        # Perturbation
        cand_perm = perturbation(current_perm, k=k_perturb)
        cand_val = objective_function(M, cand_perm)

        # Recherche locale
        cand_perm, cand_val = local_search(M, cand_perm, cand_val)

        # Critère d'acceptation
        if cand_val > best_val:
            best_val = cand_val
            best_perm = cand_perm.copy()
            current_perm = cand_perm.copy()
            current_val = cand_val

        # Enregistrement des valeurs de l'itération
        historique_best.append(best_val)
        historique_cand.append(cand_val)

    return best_perm, best_val, historique_best, historique_cand

# --- Test ---
t0 = time.time()
best_perm, best_val, hist_best, hist_cand = ils(M, max_iter=500, k_perturb=1)
t1 = time.time()

print(f"Meilleure valeur objective : {best_val}")
print(f"Temps d'exécution : {t1 - t0:.2f} s")

# --- Affichage du graphe ---
plt.figure(figsize=(10, 5))
plt.plot(hist_cand, label="Solution candidate (après recherche locale)", alpha=0.6, linestyle="--")
plt.plot(hist_best, label="Meilleure solution trouvée", linewidth=2)

plt.title("Évolution de la valeur objective au cours de l'ILS")
plt.xlabel("Itérations")
plt.ylabel("Valeur objective")
plt.legend()
plt.grid(True)
plt.show()