import pandas as pd

# Chargement des deux fichiers
sol = pd.read_csv("Projet LOP\instances\groupe_A\solutions.csv")
bench = pd.read_csv("resultats_benchmark.csv", sep=";")

# Nettoyage des noms d'instances si besoin (enlever .txt)
sol["Instance"] = sol.iloc[:, 0].astype(str).str.replace(".txt", "", regex=False).str.strip()
sol["Optimum"] = sol.iloc[:, 1]
bench["Instance"] = bench["Instance"].astype(str).str.replace(".txt", "", regex=False).str.strip()

# Fusion et calcul du gap (%) par rapport à l'optimum
df = bench.merge(sol[["Instance", "Optimum"]], on="Instance")
df["Gap_Meilleur_%"] = (df["Optimum"] - df["Meilleur_Score"]) / df["Optimum"] * 100
df["Gap_Moyen_%"] = (df["Optimum"] - df["Score_Moyen"]) / df["Optimum"] * 100

# Tableau résumé par méthode
resume = df.groupby("Methode").agg(
    Gap_Meilleur_Moy=("Gap_Meilleur_%", "mean"),
    Gap_Score_Moy=("Gap_Moyen_%", "mean"),
    Temps_Moyen_s=("Temps_Moyen_s", "mean"),
    Nb_Optimums=("Gap_Meilleur_%", lambda x: (x <= 1e-6).sum())
).round(3)

print(resume.to_string())