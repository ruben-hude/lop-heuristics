"""Figures du rapport à partir des CSV de benchmark et de réglage. Écrit des PNG dans figures/."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lop import INSTANCES_DIR, ROOT

FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


def reference(groupes):
    ref = {}
    for g in groupes:
        df = pd.read_csv(INSTANCES_DIR / f"groupe_{g}" / "solutions.csv")
        ref.update(dict(zip(df["Problem"], df["Bounds_min"])))
    return ref


def figure_benchmark_A():
    df = pd.read_csv(ROOT / "resultats" / "resultats_benchmark.csv", sep=";")
    df["Ecart"] = 100 * (df["Instance"].map(reference(["A"])) - df["Meilleur_Score"]) / df["Instance"].map(reference(["A"]))
    ordre = (df.groupby("Methode")["Ecart"].mean().sort_values().index.tolist())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    couleurs = {"ILS": "#4C72B0", "GA": "#DD8452"}
    for i, m in enumerate(ordre):
        ecarts = df.loc[df["Methode"] == m, "Ecart"].to_numpy()
        fam = df.loc[df["Methode"] == m, "Famille"].iloc[0]
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=len(ecarts))
        ax.scatter(np.full(len(ecarts), i) + jitter, ecarts, s=14, alpha=0.6, color=couleurs[fam])
        ax.hlines(np.median(ecarts), i - 0.3, i + 0.3, color="black", lw=2)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xticks(range(len(ordre)))
    ax.set_xticklabels(ordre, rotation=30, ha="right")
    ax.set_ylabel("Écart au meilleur (%) — échelle symlog")
    ax.set_title("Groupe A (50 instances, 3 runs, 2 s) : écart par instance\n(trait noir = médiane)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_benchmark_A.png", dpi=160)
    plt.close(fig)


def figure_benchmark_BC():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
    for ax, g in zip(axes, ["B", "C"]):
        df = pd.read_csv(ROOT / "resultats" / f"resultats_benchmark_{g}.csv", sep=";")
        ref = reference([g])
        df["Ecart"] = 100 * (df["Instance"].map(ref) - df["Meilleur_Score"]) / df["Instance"].map(ref)
        piv = df.pivot(index="Instance", columns="Methode", values="Ecart")
        ax.scatter(piv["GA_Insert"], piv["GA_Ameliore"], s=28, color="#DD8452", alpha=0.8)
        lim = max(piv.max().max(), 1e-3) * 1.2
        ax.plot([0, lim], [0, lim], color="grey", ls="--", lw=1)
        ax.set_xlim(-lim * 0.05, lim)
        ax.set_ylim(-lim * 0.05, lim)
        ax.set_xlabel("GA_Insert : écart au meilleur (%)")
        ax.set_title(f"Groupe {g} ({len(piv)} instances, 3 runs, 5 s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("GA_Ameliore : écart au meilleur (%)")
    fig.suptitle("Points sous la diagonale : GA_Ameliore fait mieux que GA_Insert")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_benchmark_BC.png", dpi=160)
    plt.close(fig)


def figure_grille():
    df = pd.read_csv(ROOT / "resultats" / "resultats_reglage.csv", sep=";")
    df["Ecart"] = 100 * (df["Reference"] - df["Valeur"]) / df["Reference"]
    grille = df[df["Configuration"].str.startswith("taille=")]
    moy = grille.groupby("Configuration")["Ecart"].mean()
    tailles = [20, 50, 100, 300, 1200]
    ls_vals = [0.02, 0.2, 1.0]
    mat = np.array([[moy[f"taille={t} ls={ls}"] for ls in ls_vals] for t in tailles])
    fig, ax = plt.subplots(figsize=(7, 4.8))
    im = ax.imshow(mat, cmap="viridis_r", norm=matplotlib.colors.LogNorm(vmin=mat.min(), vmax=mat.max()), aspect="auto")
    for i in range(len(tailles)):
        for j in range(len(ls_vals)):
            ax.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center",
                    color="white" if mat[i, j] > mat.min() * 3 else "black", fontsize=9)
    ax.set_xticks(range(len(ls_vals)))
    ax.set_xticklabels([f"{ls:g}" for ls in ls_vals])
    ax.set_yticks(range(len(tailles)))
    ax.set_yticklabels(tailles)
    ax.set_xlabel("Taux de recherche locale sur les enfants")
    ax.set_ylabel("Taille de population")
    ax.set_title("Écart moyen à la référence (%)\n10 instances B+C, 1 s, 2 runs", fontsize=10)
    fig.colorbar(im, ax=ax, label="Écart moyen (%), échelle log", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_grille_reglage.png", dpi=160)
    plt.close(fig)


def figure_ablation():
    df = pd.read_csv(ROOT / "resultats" / "resultats_reglage_base50.csv", sep=";")
    df["Ecart"] = 100 * (df["Reference"] - df["Valeur"]) / df["Reference"]
    ordre = ["taille=50 ls=0.2", "mutation=bloc", "survie=0.5 pression=1.5",
             "survie=0.5 pression=2", "init=gloutonne", "croisement=ppx"]
    etiquettes = ["Base retenue\n(taille 50, ls 0,2)", "+ mutation bloc", "+ survie pondérée\n(s = 1,5)",
                  "+ survie pondérée\n(s = 2)", "+ initialisation\ngloutonne", "+ croisement PPX"]
    moy, err = [], []
    for c in ordre:
        e = df.loc[df["Configuration"] == c, "Ecart"]
        moy.append(e.mean())
        err.append(e.std(ddof=1) / np.sqrt(len(e)))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    couleurs = ["#55A868"] + ["#8172B3"] * 4 + ["#C44E52"]
    ax.bar(range(len(ordre)), moy, yerr=err, capsize=4, color=couleurs, alpha=0.85)
    ax.set_xticks(range(len(ordre)))
    ax.set_xticklabels(etiquettes, fontsize=8)
    ax.set_ylabel("Écart moyen à la référence (%)")
    ax.set_title("Ablation sur la base retenue : un facteur changé à la fois\n(10 instances B+C, 1 s, 5 runs ; barres = erreur standard)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_ablation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    figure_benchmark_A()
    figure_benchmark_BC()
    figure_grille()
    figure_ablation()
    print("Figures écrites : fig_benchmark_A.png, fig_benchmark_BC.png, fig_grille_reglage.png, fig_ablation.png")
