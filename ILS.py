import gurobipy as gp
import numpy as np

#matrice initiale
M=np.array([[1, 2, 3],
            [4, 5, 6],
            [7, 8, 9]])
#définition permutation
def permute_matrix(M,i,j):
    M[i, j], M[j, i] = M[j, i], M[i, j]

#fonction objective ( somme coeff dans le triangle supp droit)
def objective_function(M):
    n = M.shape[0]
    total_cost = 0
    for i in range(n):
        for j in range(i, n):
            total_cost += M[i, j]
    return total_cost
#Générer solution initiale (mettre le max en haut à droite?)


#Recherche locale


#While:
    # Pertubation
    # Recherche locale
    # Acceptation

  