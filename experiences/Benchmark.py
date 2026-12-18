import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lop import INSTANCES_DIR, ROOT, load_instance, perturb_circulaire, perturb_insert, perturb_swap
from ils import ils
from ga import genetic_algorithm


def _run_ils(perturb, k):
    def run(M, rng, time_limit):
        return ils(M, perturb, k, rng, time_limit=time_limit)[1]
    return run


def _run_ga(ls_neighborhood):
    def run(M, rng, time_limit):
        return genetic_algorithm(M, rng, time_limit=time_limit, ls_neighborhood=ls_neighborhood)[1]
    return run


# (Nom, famille, fonction(M, rng, temps_limite) -> meilleure valeur)
METHODES = [
    ("ILS_Swap (k=1)", "ILS", _run_ils(perturb_swap, 1)),
    ("ILS_Swap (k=4)", "ILS", _run_ils(perturb_swap, 4)),
    ("ILS_Insert (k=1)", "ILS", _run_ils(perturb_insert, 1)),
    ("ILS_Insert (k=4)", "ILS", _run_ils(perturb_insert, 4)),
    ("ILS_Circulaire (k=1)", "ILS", _run_ils(perturb_circulaire, 1)),
    ("GA_Insert", "GA", _run_ga("insert")),
    ("GA_Adjacent", "GA", _run_ga("adjacent")),
]


def main():
    parser = argparse.ArgumentParser(description="Compare ILS et GA sur les instances LOP à temps limité égal.")
    parser.add_argument("--groupe", default="A", help="groupe d'instances : A, B ou C (défaut : A)")
    parser.add_argument("--temps", type=float, default=5.0, help="temps limite par run, en secondes (défaut : 5)")
    parser.add_argument("--runs", type=int, default=5, help="nombre de runs par instance et méthode (défaut : 5)")
    parser.add_argument("--seed", type=int, default=42, help="graine de base ; le run r utilise seed + r")
    parser.add_argument("--methodes", nargs="+", help="noms exacts des méthodes à lancer (défaut : toutes)")
    parser.add_argument("--sortie", default=str(ROOT / "resultats" / "resultats_benchmark.csv"), help="fichier CSV de sortie")
    args = parser.parse_args()

    noms = [nom for nom, _, _ in METHODES]
    if args.methodes is not None:
        inconnues = [m for m in args.methodes if m not in noms]
        if inconnues:
            parser.error(f"méthodes inconnues : {inconnues}. Disponibles : {noms}")
    selection = [m for m in METHODES if args.methodes is None or m[0] in args.methodes]

    fichiers = sorted((INSTANCES_DIR / f"groupe_{args.groupe}").glob("instance_*.txt"))
    if not fichiers:
        parser.error(f"aucune instance trouvée dans le groupe {args.groupe}")

    print(f"{'Instance':<18} | {'Méthode':<22} | {'Meilleur':>10} | {'Moyenne':>10} | {'Temps moy (s)':>13}")
    print("-" * 85)

    resultats = []
    for fichier in fichiers:
        nom_instance = fichier.name
        M = load_instance(fichier)

        for nom_methode, famille, run_fn in selection:
            scores = []
            temps = []
            for r in range(args.runs):
                rng = np.random.default_rng(args.seed + r)
                t0 = time.perf_counter()
                scores.append(run_fn(M, rng, args.temps))
                temps.append(time.perf_counter() - t0)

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
                "Temps_Moyen_s": mean_time,
                "Famille": famille,
            })

    Path(args.sortie).parent.mkdir(parents=True, exist_ok=True)
    with open(args.sortie, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=resultats[0].keys(), delimiter=";")
        writer.writeheader()
        writer.writerows(resultats)

    print(f"\nBenchmark terminé ! Résultats sauvegardés dans '{args.sortie}'.")


if __name__ == "__main__":
    main()
