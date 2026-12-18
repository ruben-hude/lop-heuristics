"""Iterated Local Search pour le LOP."""
import time

from lop import local_search_adjacent, objective


def ils(M, perturb, k, rng, max_iter=None, time_limit=None):
    """Retourne (meilleure permutation, meilleure valeur, historique des meilleures valeurs).

    Un candidat est accepté seulement s'il améliore strictement la meilleure solution.
    Au moins un critère d'arrêt (max_iter ou time_limit, en secondes) est requis.
    """
    if max_iter is None and time_limit is None:
        raise ValueError("Il faut max_iter ou time_limit.")

    start = time.perf_counter()
    n = M.shape[0]
    perm = rng.permutation(n)
    val = objective(M, perm)
    perm, val = local_search_adjacent(M, perm, val)

    history = [val]
    iteration = 0
    while (max_iter is None or iteration < max_iter) and (
        time_limit is None or time.perf_counter() - start < time_limit
    ):
        cand = perturb(perm, k, rng)
        cand_val = objective(M, cand)
        cand, cand_val = local_search_adjacent(M, cand, cand_val)
        if cand_val > val:
            perm, val = cand, cand_val
        history.append(val)
        iteration += 1

    return perm, val, history
