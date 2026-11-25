import gurobipy as gp
import numpy as np

#matrice initiale
M=np.array([[1, 2, 3],
            [4, 5, 6],
            [7, 8, 9]])
#définition permutation
def permute_matrix(M, permutation):
    return M[np.ix_(permutation, permutation)]

#fonction objective ( somme coeff dans le triangle supp droit)
def objective_function(M, permutation):
    n = M.shape[0]
    total_cost = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_cost += M[i, j]
    return total_cost
#Générer solution initiale (mettre le max en haut à droite?)
def initial_solution(M):
    n = M.shape[0]
    permutation = np.random.permutation(n)
    return permutation

#Recherche locale
# Test
permutation = initial_solution(M)

print("Permutation :", permutation)
print("Matrice permutée :")
print(permute_matrix(M, permutation))

print("Valeur objective :",
      objective_function(M, permutation))

#While:
    # Pertubation
    # Recherche locale
    # Acceptation

  