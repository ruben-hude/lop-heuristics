import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lop import INSTANCES_DIR, ROOT

# Les solutions de tous les groupes : les noms d'instances sont uniques entre groupes.
sol = pd.concat(
    [pd.read_csv(f) for f in sorted(INSTANCES_DIR.glob("groupe_*/solutions.csv"))],
    ignore_index=True,
)
bench = pd.read_csv(ROOT / "resultats" / "resultats_benchmark.csv", sep=";")

sol["Instance"] = sol["Problem"].astype(str).str.replace(".txt", "", regex=False).str.strip()
sol["Optimum"] = sol["Bounds_min"]
bench["Instance"] = bench["Instance"].astype(str).str.replace(".txt", "", regex=False).str.strip()

df = bench.merge(sol[["Instance", "Optimum"]], on="Instance")
df["Gap_Meilleur_%"] = (df["Optimum"] - df["Meilleur_Score"]) / df["Optimum"] * 100
df["Gap_Moyen_%"] = (df["Optimum"] - df["Score_Moyen"]) / df["Optimum"] * 100


def resume(colonne):
    return df.groupby(colonne).agg(
        Gap_Meilleur_Moy=("Gap_Meilleur_%", "mean"),
        Gap_Score_Moy=("Gap_Moyen_%", "mean"),
        Temps_Moyen_s=("Temps_Moyen_s", "mean"),
        Nb_Optimums=("Gap_Meilleur_%", lambda x: (x <= 1e-6).sum()),
    ).round(3)


print("Par méthode :")
print(resume("Methode").to_string())
print("\nPar famille :")
print(resume("Famille").to_string())
