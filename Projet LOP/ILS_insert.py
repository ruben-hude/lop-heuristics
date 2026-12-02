import gurobipy as gp
import numpy as np
import matplotlib.pyplot as plt

#matrice initiale
M = np.loadtxt("Projet LOP/instances/groupe_A/instance_001.txt", skiprows=1, dtype=int)

#définition permutation
def permute_matrix(M, permutation):
    return M[np.ix_(permutation, permutation)]

#fonction objective ( somme coeff dans le triangle supp droit)
def objective_function(M, permutation):
    M_perm = M[np.ix_(permutation, permutation)]
    return int(np.triu(M_perm, k=1).sum())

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

#On fait la recherhce locale
def local_serch(M, permutation):
    current = permutation.copy()
    n = len(current)
    improved = True 

    while improved :
        improved = False

        #on construit tous les mouvement "insert"
        mouvement = [(i,j) for i in range(n)
                            for j in range(n) if i != j]
        
        #introduction d'aléatoire dans le parcours
        np.random.shuffle(mouvement)
        for i, j in mouvement :
            voisin = insert(current, i, j)

        #comparaison des scores
        if objective_function(M,voisin) > objective_function(M, current) :
            current = voisin
            improved = True
            break
    return current

#ILS
def ILS(M, max_itération ) :
    current = initial_solution(M)
    current = local_serch(M, current)

    best = current.copy()
    best_score = objective_function(M, best)
    hist_best = [best_score]
    hist_current = [best_score]

    for interation in range(max_itération):
        current= perturbation(current, k=10)
        current = local_serch(M, current)
        current_score = objective_function(M, current)

        if current_score > best_score :
            best = current.copy()
            best_score = current_score

        print (f"Itération {interation +1} : Meilleur Score = {best_score}")
        hist_best.append(best_score)
        hist_current.append(current_score)
    return best, best_score, hist_best, hist_current

# Exécution de l'algo ILS
best_solution, best_score, hist_best, hist_current = ILS(M, max_itération=50)

print("\n=======RESULTAT=======")
print("La meilleure permutation :", best_solution)
print("Le meilleur score :", best_score)

# --- Affichage du graphe ---
plt.figure(figsize=(10, 5))
plt.plot(hist_current, label="Score après perturbation + recherche locale", marker="o", linestyle="--", alpha=0.6)
plt.plot(hist_best, label="Meilleur score trouvé", marker="o", linewidth=2)

plt.title("Évolution des solutions (ILS avec Insert)")
plt.xlabel("Itérations")
plt.ylabel("Valeur objective")
plt.legend()
plt.grid(True)
plt.show()