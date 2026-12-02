import numpy as np
import time

# 1. Chargement de l'instance (utilisez r"..." pour éviter les bugs avec les "\")
M = np.loadtxt("Projet LOP/instances/groupe_A/instance_001.txt", skiprows=1, dtype=int)

# 2. Fonction objectif (somme du triangle supérieur strict)
def objective_function(M, permutation):
    M_perm = M[np.ix_(permutation, permutation)]
    return int(np.triu(M_perm, k=1).sum())

# 3. Solution initiale aléatoire
def initial_solution(M):
    return np.random.permutation(M.shape[0])

# 4. Recherche locale :
# 
# échanges d'éléments voisins (adjacents)
def local_search(M, perm, current_val):
    n = len(perm)
    perm = perm.copy()
    improved = True

    while improved:
        improved = False
        for i in range(n - 1):
            u, v = perm[i], perm[i + 1]
            # Gain exact si on inverse u et v
            delta = M[v, u] - M[u, v]

            if delta > 0:
                perm[i], perm[i + 1] = v, u
                current_val += delta
                improved = True

    return perm, current_val

# 5. Perturbation : k échanges (swaps) aléatoires
def perturbation(perm, k=4):
    new_perm = perm.copy()
    n = len(new_perm)
    for _ in range(k):
        i, j = np.random.choice(n, size=2, replace=False)
        new_perm[i], new_perm[j] = new_perm[j], new_perm[i]
    return new_perm

# 6. Boucle principale ILS
def ils(M, max_iter=100, k_perturb=1):
    # Solution initiale + première recherche locale
    current_perm = initial_solution(M)
    current_val = objective_function(M, current_perm)
    current_perm, current_val = local_search(M, current_perm, current_val)

    best_perm = current_perm.copy()
    best_val = current_val

    for it in range(max_iter):
        # Perturbation
        cand_perm = perturbation(current_perm, k=k_perturb)
        cand_val = objective_function(M, cand_perm)

        # Recherche locale
        cand_perm, cand_val = local_search(M, cand_perm, cand_val)

        # Critère d'acceptation (on garde si meilleur)
        if cand_val > best_val:
            best_val = cand_val
            best_perm = cand_perm.copy()
            current_perm = cand_perm.copy()
            current_val = cand_val

    return best_perm, best_val

# --- Test ---
t0 = time.time()
best_perm, best_val = ils(M, max_iter=50, k_perturb=4)
t1 = time.time()

print(f"Meilleure valeur objective : {best_val}")
print(f"Temps d'exécution : {t1 - t0:.2f} s")
print("Meilleure permutation :", best_perm)