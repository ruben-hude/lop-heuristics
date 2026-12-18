"""Ablation du GA : chaque configuration ne change qu'un facteur par rapport au portage fidèle.

Lance les configurations sur les premières instances des groupes choisis, à temps égal,
et affiche l'écart moyen à la référence (Bounds_min). Écrit resultats_reglage.csv.
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lop import INSTANCES_DIR, ROOT, load_instance
from ga import genetic_algorithm

TAILLES = (20, 50, 100, 300, 1200)
TAUX_LS = (0.02, 0.2, 1.0)

CONFIGURATIONS = [
    *[
        (f"taille={t} ls={ls}", dict(population_size=t, local_search_rate=ls))
        for t, ls in product(TAILLES, TAUX_LS)
    ],
    ("croisement=ppx", dict(crossover="ppx")),
    ("mutation=bloc", dict(mutation="bloc")),
    ("survie=0.5 pression=1.5", dict(survivor_rate=0.5, selection_pressure=1.5)),
    ("survie=0.5 pression=2", dict(survivor_rate=0.5, selection_pressure=2.0)),
    ("init=gloutonne", dict(initialisation="gloutonne", greedy_fraction=0.5, greedy_noise=0.1)),
]


def _run(args):
    nom, options, fichier, seed, temps = args
    M = load_instance(fichier)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    _, val, _ = genetic_algorithm(M, rng, time_limit=temps, **options)
    return nom, fichier.name, seed, val, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description="Ablation des paramètres du GA à temps égal.")
    parser.add_argument("--groupes", nargs="+", default=["B", "C"], help="groupes d'instances (défaut : B C)")
    parser.add_argument("--n", type=int, default=5, help="nombre d'instances par groupe (défaut : 5)")
    parser.add_argument("--temps", type=float, default=1.0, help="temps limite par run en secondes (défaut : 1)")
    parser.add_argument("--runs", type=int, default=2, help="runs par instance et configuration (défaut : 2)")
    parser.add_argument("--seed", type=int, default=42, help="graine de base ; le run r utilise seed + r")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() // 2), help="processus en parallèle")
    parser.add_argument("--sortie", default=str(ROOT / "resultats" / "resultats_reglage.csv"), help="fichier CSV de sortie")
    parser.add_argument("--base", default="{}", help="paramètres communs à toutes les configurations, en JSON")
    parser.add_argument("--filtre", nargs="+", help="ne lancer que les configurations dont le nom contient un de ces textes")
    args = parser.parse_args()

    base = json.loads(args.base)
    configurations = [
        (nom, {**base, **options})
        for nom, options in CONFIGURATIONS
        if args.filtre is None or any(f in nom for f in args.filtre)
    ]
    if not configurations:
        parser.error("aucune configuration ne correspond à --filtre")

    fichiers = []
    for groupe in args.groupes:
        dossier = INSTANCES_DIR / f"groupe_{groupe}"
        fichiers += sorted(dossier.glob("instance_*.txt"))[:args.n]
    reference = {}
    for groupe in args.groupes:
        df = pd.read_csv(INSTANCES_DIR / f"groupe_{groupe}" / "solutions.csv")
        reference.update(dict(zip(df["Problem"], df["Bounds_min"])))

    taches = [
        (nom, options, fichier, args.seed + r, args.temps)
        for nom, options in configurations
        for fichier in fichiers
        for r in range(args.runs)
    ]
    print(f"{len(taches)} runs ({len(configurations)} configurations, {len(fichiers)} instances, {args.runs} runs)")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        resultats = list(pool.map(_run, taches))

    df = pd.DataFrame(resultats, columns=["Configuration", "Instance", "Graine", "Valeur", "Temps_s"])
    df["Reference"] = df["Instance"].map(reference)
    df["Ecart_pct"] = 100 * (df["Reference"] - df["Valeur"]) / df["Reference"]
    synthese = (
        df.groupby("Configuration", sort=False)
        .agg(Ecart_moyen_pct=("Ecart_pct", "mean"), Reference_atteinte=("Ecart_pct", lambda e: int((e <= 0).sum())))
        .reset_index()
    )
    print(synthese.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    Path(args.sortie).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.sortie, sep=";", index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"\nRésultats détaillés sauvegardés dans '{args.sortie}'.")


if __name__ == "__main__":
    main()
