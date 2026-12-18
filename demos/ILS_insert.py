import time

import matplotlib.pyplot as plt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ils import ils
from lop import INSTANCES_DIR, load_instance, perturb_circulaire

M = load_instance(INSTANCES_DIR / "groupe_A" / "instance_001.txt")
rng = np.random.default_rng(42)

t0 = time.time()
best_perm, best_val, hist_best = ils(M, perturb_circulaire, 1, rng, max_iter=500)
t1 = time.time()

print(f"Meilleure valeur objective : {best_val}")
print(f"Temps d'exécution : {t1 - t0:.2f} s")

plt.figure(figsize=(10, 5))
plt.plot(hist_best, label="Meilleure solution trouvée", linewidth=2)
plt.title("Évolution de la valeur objective au cours de l'ILS (circulaire)")
plt.xlabel("Itérations")
plt.ylabel("Valeur objective")
plt.legend()
plt.grid(True)
plt.show()
