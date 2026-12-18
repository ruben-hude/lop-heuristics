import time

import matplotlib.pyplot as plt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ga import genetic_algorithm
from lop import INSTANCES_DIR, load_instance

M = load_instance(INSTANCES_DIR / "groupe_A" / "instance_001.txt")
rng = np.random.default_rng(42)

t0 = time.time()
best_perm, best_val, history = genetic_algorithm(M, rng, time_limit=20)
t1 = time.time()

print(f"Meilleure valeur objective : {best_val}")
print(f"Nombre de générations : {len(history)}")
print(f"Temps d'exécution : {t1 - t0:.2f} s")

plt.figure(figsize=(10, 5))
plt.plot(range(1, len(history) + 1), history)
plt.xlabel("Génération")
plt.ylabel("Meilleure valeur de l'objectif")
plt.title("Convergence de l'algorithme génétique pour le LOP")
plt.grid(True)
plt.show()
