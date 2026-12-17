import glob
import os
import time
import csv
import numpy as np

# --- 1. Fonctions de base ---
def objective_function(M, permutation):
    M_perm = M[np.ix_(permutation, permutation)]
    return int(np.triu(M_perm, k=1).sum())

def initial_solution(M):
    return np.random.permutation(M.shape[0])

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

# --- 2. Les différentes perturbations à comparer ---
def perturb_swap(perm, k):
    new_perm = perm.copy()
    n = len(new_perm)
    for _ in range(k):
        i, j = np.random.choice(n, size=2, replace=False)
        new_perm[i], new_perm[j] = new_perm[j], new_perm[i]
    return new_perm

def perturb_insert(perm, k):
    new_perm = perm.copy()
    n = len(new_perm)
    for _ in range(k):
        i, j = np.random.choice(n, size=2, replace=False)
        elem = new_perm[i]
        new_perm = np.delete(new_perm, i)
        new_perm = np.insert(new_perm, j, elem)
    return new_perm

def perturb_circulaire(perm, k):
    new_perm = perm.copy()
    n = len(new_perm)
    for _ in range(k):
        i = np.random.randint(1, n)
        new_perm = np.concatenate((new_perm[i:], new_perm[:i]))
    return new_perm

# --- 3. Algorithme ILS générique ---
def ils(M, perturb_func, max_iter=500, k_perturb=1):
    current_perm = initial_solution(M)
    current_val = objective_function(M, current_perm)
    current_perm, current_val = local_search(M, current_perm, current_val)

    best_perm = current_perm.copy()
    best_val = current_val

    for _ in range(max_iter):
        cand_perm = perturb_func(current_perm, k=k_perturb)
        cand_val = objective_function(M, cand_perm)
        cand_perm, cand_val = local_search(M, cand_perm, cand_val)

        if cand_val > best_val:
            best_val = cand_val
            best_perm = cand_perm.copy()
            current_perm = cand_perm.copy()
            current_val = cand_val

    return best_perm, best_val

# --- 4. Configuration du Benchmark ---
dossier_instances = "Projet LOP/instances/groupe_A/*.txt"
fichiers = sorted(glob.glob(dossier_instances))

# Liste des méthodes à tester : (Nom, fonction de perturbation, valeur de k)
methodes = [
    ("ILS_Swap (k=1)", perturb_swap, 1),
    ("ILS_Swap (k=4)", perturb_swap, 4),
    ("ILS_Insert (k=1)", perturb_insert, 1),
    ("ILS_Insert (k=4)", perturb_insert, 4),
    ("ILS_Circulaire (k=1)", perturb_circulaire, 1),
]

nb_runs = 5        # Nombre d'exécutions par instance (pour faire une moyenne)
max_iter = 500     # Nombre d'itérations ILS
resultats = []

# --- 5. Exécution du Benchmark ---
print(f"{'Instance':<18} | {'Méthode':<22} | {'Meilleur':>10} | {'Moyenne':>10} | {'Temps moy (s)':>13}")
print("-" * 85)

for fichier in fichiers:
    nom_instance = os.path.basename(fichier)
    M = np.loadtxt(fichier, skiprows=1, dtype=int)

    for nom_methode, func, k in methodes:
        scores = []
        temps = []

        for _ in range(nb_runs):
            t0 = time.time()
            _, val = ils(M, func, max_iter=max_iter, k_perturb=k)
            t1 = time.time()
            scores.append(val)
            temps.append(t1 - t0)

        best_score = int(np.max(scores))
        mean_score = round(float(np.mean(scores)), 1)
        std_score = round(float(np.std(scores)), 1)
        mean_time = round(float(np.mean(temps)), 3)

        print(f"{nom_instance:<18} | {nom_methode:<22} | {best_score:>10} | {mean_score:>10} | {mean_time:>13.3f}")

        resultats.append({
            "Instance": nom_instance,
            "Methode": nom_methode,
            "Meilleur_Score": best_score,
            "Score_Moyen": mean_score,
            "Ecart_Type": std_score,
            "Temps_Moyen_s": mean_time
        })

# --- 6. Export en CSV  ---
with open("resultats_benchmark.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=resultats[0].keys(), delimiter=";")
    writer.writeheader()
    writer.writerows(resultats)

print("\nBenchmark terminé ! Résultats sauvegardés dans 'resultats_benchmark.csv'.")