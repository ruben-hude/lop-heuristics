"""Algorithme génétique pour le LOP (portage de projetlopgamodifié.py)."""
import time

import numpy as np

from lop import local_search_adjacent, local_search_insert, objective

LS_NEIGHBORHOODS = ("insert", "adjacent")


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
):
    """Retourne (meilleure permutation, meilleure valeur, meilleur score par génération).

    Arrêt à `generations` générations et/ou après `time_limit` secondes ; au moins un des deux est requis.
    `ls_neighborhood` choisit la recherche locale appliquée aux enfants : "insert" ou "adjacent".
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

    def crossover(p1, p2):
        left, right = sorted(rng.choice(n, size=2, replace=False).tolist())
        return child_from(p1, p2, left, right), child_from(p2, p1, left, right)

    def mutate(individual):
        result = individual.tolist()
        if n >= 2 and rng.random() < mutation_rate:
            for _ in range(rng.integers(1, 4)):
                i, j = rng.integers(n, size=2).tolist()
                result.insert(j, result.pop(i))
        return np.array(result, dtype=np.int64)

    def improve(individual):
        if rng.random() >= local_search_rate:
            return individual
        if ls_neighborhood == "insert":
            return local_search_insert(matrix, individual, rng)
        return local_search_adjacent(matrix, individual, objective(matrix, individual))[0]

    population = [rng.permutation(n) for _ in range(population_size)]
    best_solution = None
    best_score = None
    history = []
    generation = 0

    while True:
        scores = [objective(matrix, ind) for ind in population]
        idx = int(np.argmax(scores))
        if best_score is None or scores[idx] > best_score:
            best_score = scores[idx]
            best_solution = population[idx].copy()
        history.append(best_score)

        generation += 1
        if (generations is not None and generation >= generations) or out_of_time():
            break

        elite_indices = np.argsort(scores)[-elite_size:][::-1]
        new_population = [population[i].copy() for i in elite_indices]
        seen = {tuple(ind.tolist()) for ind in new_population}
        n_immigrants = int(immigrant_rate * population_size)
        target = population_size - n_immigrants
        attempts = 0

        while len(new_population) < target and attempts < 50 * population_size and not out_of_time():
            attempts += 1
            parent1 = select_parent(population, scores)
            parent2 = select_parent(population, scores)
            if rng.random() < crossover_rate:
                child1, child2 = crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            for child in (child1, child2):
                child = improve(mutate(child))
                key = tuple(child.tolist())
                if key not in seen and len(new_population) < target:
                    seen.add(key)
                    new_population.append(child)

        while len(new_population) < population_size:
            new_population.append(rng.permutation(n))

        population = new_population

    return best_solution, best_score, history
