"""Algorithme génétique pour le LOP (portage de projetlopgamodifié.py, puis variantes).

Les valeurs par défaut reproduisent le portage fidèle du code du camarade. Chaque
variante se active par un paramètre, pour pouvoir l'isoler par ablation.
"""
import time

import numpy as np

from lop import local_search_adjacent, local_search_insert, objective

LS_NEIGHBORHOODS = ("insert", "adjacent")
CROSSOVERS = ("ox", "ppx")
MUTATIONS = ("insert", "bloc")
INITIALISATIONS = ("aleatoire", "gloutonne")


def greedy_order(matrix, rng, noise):
    """Permutation triée par (somme de la ligne - somme de la colonne), avec du bruit gaussien.

    Le bruit vaut `noise` fois l'écart-type des scores ; noise=0 donne un ordre déterministe.
    """
    n = matrix.shape[0]
    scores = matrix.sum(axis=1) - matrix.sum(axis=0)
    spread = float(scores.std()) or 1.0
    keys = scores + rng.normal(0.0, noise * spread, size=n)
    return np.argsort(-keys, kind="stable").astype(np.int64)


def ppx_child(a, b):
    """PPX alterné : on prend à tour de rôle le prochain gène non utilisé de a, puis de b.

    Un parent est parcouru par son propre pointeur, en sautant les gènes déjà utilisés.
    L'ordre relatif de chaque parent est donc conservé dans l'enfant.
    """
    n = len(a)
    child = np.empty(n, dtype=np.int64)
    used = np.zeros(n, dtype=bool)
    parents = (a, b)
    pointers = [0, 0]
    turn = 0
    for k in range(n):
        parent = parents[turn]
        while used[parent[pointers[turn]]]:
            pointers[turn] += 1
        gene = parent[pointers[turn]]
        child[k] = gene
        used[gene] = True
        turn ^= 1
    return child


def genetic_algorithm(
    matrix,
    rng,
    population_size=1200,
    generations=None,
    time_limit=None,
    crossover_rate=0.9,
    mutation_rate=0.3,
    elite_size=2,
    tournament_size=3,
    immigrant_rate=0.1,
    local_search_rate=0.02,
    ls_neighborhood="insert",
    crossover="ox",
    mutation="insert",
    survivor_rate=None,
    selection_pressure=1.5,
    initialisation="aleatoire",
    greedy_fraction=0.5,
    greedy_noise=0.1,
):
    """Retourne (meilleure permutation, meilleure valeur, meilleur score par génération).

    Arrêt à `generations` générations et/ou après `time_limit` secondes ; au moins un des deux est requis.

    Variantes (les valeurs par défaut sont celles du portage fidèle) :
    - `ls_neighborhood` : recherche locale des enfants, "insert" ou "adjacent" ;
    - `crossover` : "ox" (Order Crossover) ou "ppx" (PPX alterné) ;
    - `mutation` : "insert" (1 à 3 insertions d'un élément) ou "bloc" (1 à 3 déplacements d'un bloc contigu) ;
    - `survivor_rate` : None garde les `elite_size` meilleurs. Une valeur dans ]0, 1[ garde
      cette fraction de la population, tirée sans remise avec un poids de rang linéaire de pression
      `selection_pressure` (entre 1 : uniforme, et 2 : très favorable aux meilleurs). Les `elite_size`
      meilleurs survivent toujours ;
    - `initialisation` : "aleatoire" (permutations uniformes) ou "gloutonne" (une fraction
      `greedy_fraction` de la population vient de `greedy_order`, avec un bruit `greedy_noise`).
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("La matrice doit être carrée.")
    if population_size < 2:
        raise ValueError("population_size doit être >= 2.")
    if generations is None and time_limit is None:
        raise ValueError("Il faut generations ou time_limit.")
    if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1 or not 0 <= local_search_rate <= 1:
        raise ValueError("Les taux doivent être entre 0 et 1.")
    if not 1 <= elite_size < population_size:
        raise ValueError("elite_size doit être entre 1 et population_size - 1.")
    if tournament_size < 1:
        raise ValueError("tournament_size doit être >= 1.")
    if ls_neighborhood not in LS_NEIGHBORHOODS:
        raise ValueError(f"ls_neighborhood doit valoir {LS_NEIGHBORHOODS}.")
    if crossover not in CROSSOVERS:
        raise ValueError(f"crossover doit valoir {CROSSOVERS}.")
    if mutation not in MUTATIONS:
        raise ValueError(f"mutation doit valoir {MUTATIONS}.")
    if initialisation not in INITIALISATIONS:
        raise ValueError(f"initialisation doit valoir {INITIALISATIONS}.")
    if survivor_rate is not None and not 0 < survivor_rate < 1:
        raise ValueError("survivor_rate doit être dans ]0, 1[ ou None.")
    if not 1 <= selection_pressure <= 2:
        raise ValueError("selection_pressure doit être entre 1 et 2.")
    if not 0 <= greedy_fraction <= 1 or greedy_noise < 0:
        raise ValueError("greedy_fraction doit être entre 0 et 1, et greedy_noise >= 0.")

    n = matrix.shape[0]
    start = time.perf_counter()

    def out_of_time():
        return time_limit is not None and time.perf_counter() - start >= time_limit

    def select_parent(population, scores):
        k = min(tournament_size, len(population))
        candidates = rng.choice(len(population), size=k, replace=False)
        winner = max(candidates, key=lambda idx: scores[idx])
        return population[winner].copy()

    def child_from(a, b, left, right):
        child = np.full(n, -1, dtype=np.int64)
        child[left:right + 1] = a[left:right + 1]
        used = set(child[left:right + 1].tolist())
        remaining = [x for x in b.tolist() if x not in used]
        empty = [i for i in range(n) if child[i] == -1]
        for pos, gene in zip(empty, remaining):
            child[pos] = gene
        return child

    def ox_crossover(p1, p2):
        left, right = sorted(rng.choice(n, size=2, replace=False).tolist())
        return child_from(p1, p2, left, right), child_from(p2, p1, left, right)

    def cross(p1, p2):
        if crossover == "ppx":
            return ppx_child(p1, p2), ppx_child(p2, p1)
        return ox_crossover(p1, p2)

    def mutate(individual):
        result = individual.tolist()
        if n >= 2 and rng.random() < mutation_rate:
            for _ in range(rng.integers(1, 4)):
                if mutation == "bloc":
                    max_len = min(n, max(2, n // 10))
                    length = int(rng.integers(2, max_len + 1))
                    i = int(rng.integers(0, n - length + 1))
                    block = result[i:i + length]
                    del result[i:i + length]
                    j = int(rng.integers(0, len(result) + 1))
                    result[j:j] = block
                else:
                    i, j = rng.integers(n, size=2).tolist()
                    result.insert(j, result.pop(i))
        return np.array(result, dtype=np.int64)

    def improve(individual):
        if rng.random() >= local_search_rate:
            return individual
        if ls_neighborhood == "insert":
            return local_search_insert(matrix, individual, rng)
        return local_search_adjacent(matrix, individual, objective(matrix, individual))[0]

    def select_survivors(order, n_immigrants):
        """`order` : indices de la population du meilleur au moins bon."""
        if survivor_rate is None:
            return order[:elite_size]
        target = population_size - n_immigrants
        n_keep = min(max(elite_size, int(round(survivor_rate * population_size))), target)
        n_extra = n_keep - elite_size
        rest = order[elite_size:]
        if n_extra <= 0 or len(rest) < 2:
            return order[:elite_size]
        ranks = np.arange(len(rest))
        weights = selection_pressure - 2 * (selection_pressure - 1) * ranks / (len(rest) - 1)
        chosen = rng.choice(len(rest), size=n_extra, replace=False, p=weights / len(rest))
        return np.concatenate((order[:elite_size], rest[chosen]))

    if initialisation == "gloutonne":
        n_greedy = int(round(greedy_fraction * population_size))
    else:
        n_greedy = 0
    population = [greedy_order(matrix, rng, greedy_noise) for _ in range(n_greedy)]
    population += [rng.permutation(n) for _ in range(population_size - n_greedy)]
    scores = [objective(matrix, ind) for ind in population]
    best_solution = None
    best_score = None
    history = []
    generation = 0

    while True:
        idx = int(np.argmax(scores))
        if best_score is None or scores[idx] > best_score:
            best_score = scores[idx]
            best_solution = population[idx].copy()
        history.append(best_score)

        generation += 1
        if (generations is not None and generation >= generations) or out_of_time():
            break

        n_immigrants = int(immigrant_rate * population_size)
        target = population_size - n_immigrants
        order = np.argsort(scores)[::-1]
        survivors = select_survivors(order, n_immigrants)
        new_population = [population[i].copy() for i in survivors]
        new_scores = [scores[i] for i in survivors]
        seen = {tuple(ind.tolist()) for ind in new_population}
        attempts = 0

        while len(new_population) < target and attempts < 50 * population_size and not out_of_time():
            attempts += 1
            parent1 = select_parent(population, scores)
            parent2 = select_parent(population, scores)
            if rng.random() < crossover_rate:
                child1, child2 = cross(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            for child in (child1, child2):
                child = improve(mutate(child))
                key = tuple(child.tolist())
                if key not in seen and len(new_population) < target:
                    seen.add(key)
                    new_population.append(child)
                    new_scores.append(objective(matrix, child))

        while len(new_population) < population_size:
            individual = rng.permutation(n)
            new_population.append(individual)
            new_scores.append(objective(matrix, individual))

        population = new_population
        scores = new_scores

    return best_solution, best_score, history
