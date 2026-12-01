import gurobipy as gp
import numpy as np

#matrice initiale
M = np.loadtxt("instances\groupe_A\instance_001.txt", skiprows=1, dtype=int)

#définition permutation
def permute_matrix(M, permutation):
    return M[np.ix_(permutation, permutation)]

#fonction objective ( somme coeff dans le triangle supp droit)
def objective_function(M):
    n = M.shape[0]
    total_cost = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_cost += M[i, j]
    return total_cost

#Générer solution initiale 
def initial_solution(M):
    n = M.shape[0]
    permutation = np.random.permutation(n)
    return permutation

# Perturbation
def perturbation(permutation):
    return permutation.copy()

#Recherche locale
def local_search(M, permutation):
    return permutation.copy()
# Acceptation
def acceptation(M, perm_actuelle, perm_candidate):
    if objective_function(M, perm_candidate) > objective_function(M, perm_actuelle):
        return perm_candidate
    return perm_actuelle

# Boucle
permutation = initial_solution(M)
permutation = local_search(M, permutation)

iteration = 0
max_iterations = 10

while iteration < max_iterations:
    # Perturbation
    perm_p = perturbation(permutation)
    # Recherche locale
    perm_ls = local_search(M, perm_p)
    # Acceptation
    permutation = acceptation(M, permutation, perm_ls)
    
    iteration += 1

# Test
M_perm = permute_matrix(M, permutation)

print("Permutation :", permutation)
print("Matrice permutée :")
print(M_perm)
print("Valeur objective :", objective_function(M_perm))