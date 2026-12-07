import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import dynamique des données et des modèles Gurobi
from Robuste import (
    I, J, S, t, delta, req_s, CF, CO, gamma, H, O_max, RHO,
    solve_robust_bertsimas_sim
)
from Stochastique import solve_stochastic_saa

# ==========================================================
# 1. PARAMÈTRES DE SIMULATION ET STYLE GRAPHIQUE
# ==========================================================
N_SIM = 10000
rng = np.random.default_rng(12345)

HEX_NAVY  = '#1B365D'
HEX_TEAL  = '#2A6F7B'
HEX_RUST  = '#B84A39'
HEX_SLATE = '#475569'
HEX_GREEN = '#2E6F40'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'axes.edgecolor': '#CBD5E1',
    'axes.linewidth': 0.8,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.8,
    'ytick.labelsize': 8.8,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

# Scénarios hors-échantillon (10 000 semaines)
xi_unif   = np.column_stack([rng.uniform(0, delta[i], size=N_SIM) for i in I])
xi_stress = np.column_stack([rng.beta(3, 1, size=N_SIM) * delta[i] for i in I])

# ==========================================================
# 2. FONCTION D'ÉVALUATION HORS-ÉCHANTILLON
# ==========================================================
def evaluate_plan(plan, xi_matrix, label=""):
    planned_cost = sum(
        gamma[j] * (CF[plan['y'][j]] + CO[plan['y'][j]] * plan['o'][j])
        for j in plan['y']
    )
    total_penalties = np.zeros(N_SIM)
    any_delay = np.zeros(N_SIM, dtype=bool)
    day_stats = []

    for j in J:
        if j in plan['y']:
            spec = plan['y'][j]
            pts = [i for i in I if plan['x'][i] == j]
            nom_time = sum(t[i] for i in pts)
            cap = H + plan['o'][j]

            real_times = nom_time + xi_matrix[:, pts].sum(axis=1)
            delays = np.maximum(0.0, real_times - cap)

            total_penalties += gamma[j] * RHO * delays
            any_delay |= (delays > 1e-6)

            day_stats.append({
                'Jour': j,
                'Spécialité': spec,
                'OT planifié (h)': round(plan['o'][j], 2),
                'Risque retard (%)': round(np.mean(delays > 1e-6) * 100, 1),
                'Retard moy (min)': round(np.mean(delays) * 60, 1)
            })
        else:
            day_stats.append({
                'Jour': j,
                'Spécialité': 'FERMÉ',
                'OT planifié (h)': 0.0,
                'Risque retard (%)': 0.0,
                'Retard moy (min)': 0.0
            })

    total_costs = planned_cost + total_penalties
    summary = {
        'Modèle': label,
        'Planifié (€)': round(planned_cost, 1),
        'Moyen (€)': round(np.mean(total_costs), 1),
        'Q95 (€)': round(np.percentile(total_costs, 95), 1),
        'Risque (%)': round(np.mean(any_delay) * 100, 1)
    }
    return summary, pd.DataFrame(day_stats)

# ==========================================================
# 3. FONCTIONS DE GÉNÉRATION DES 5 GRAPHIQUES (100 % DYNAMIQUES)
# ==========================================================
def plot_data_overview():
    specs_sorted = sorted(S)
    labels, nom_h, wc_add = [], [], []
    for s in specs_sorted:
        pts = [i for i in I if req_s[i] == s]
        n_h = sum(t[i] for i in pts)
        w_h = sum(delta[i] for i in pts)
        labels.append(f"{s}\n({len(pts)} pts)")
        nom_h.append(n_h)
        wc_add.append(w_h)

    fig, ax = plt.subplots(figsize=(5.8, 3.9), dpi=300)
    x = np.arange(len(specs_sorted))
    w = 0.52

    ax.bar(x, nom_h, width=w, color=HEX_NAVY, label='Durée nominale (h)')
    ax.bar(x, wc_add, width=w, bottom=nom_h, color='#9FB3C8', label='Déviation max possible (h)')
    ax.axhline(H, color=HEX_SLATE, linestyle='--', linewidth=1.0, label=f'Capacité standard ({H:.0f}h/j)')
    ax.axhline(H + O_max, color=HEX_RUST, linestyle=':', linewidth=1.2, label=f'Plafond légal ({H+O_max:.0f}h/j)')

    for i in range(len(specs_sorted)):
        tot = nom_h[i] + wc_add[i]
        ax.text(x[i], nom_h[i] / 2, f"{nom_h[i]:.1f}h", ha='center', va='center', color='white', fontsize=8.5, fontweight='bold')
        ax.text(x[i], tot + 0.4, f"{tot:.1f}h", ha='center', va='bottom', color=HEX_NAVY, fontsize=8.8, fontweight='bold')

    ax.set_ylabel('Heures hebdomadaires (h)', color=HEX_SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=HEX_SLATE)
    ax.set_ylim(0, max(n + a for n, a in zip(nom_h, wc_add)) * 1.18)
    ax.grid(axis='y', linestyle='-', alpha=0.2, color='#94A3B8')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8, frameon=False)

    plt.tight_layout()
    plt.savefig('fig_data.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_uniform_results(df_unif):
    models_lbl = [m.replace(" (", "\n(") for m in df_unif['Modèle']]
    c_plan = df_unif['Planifié (€)'].values / 1000.0
    c_mean = df_unif['Moyen (€)'].values / 1000.0
    c_q95  = df_unif['Q95 (€)'].values / 1000.0
    risk_u = df_unif['Risque (%)'].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 3.5), dpi=300, gridspec_kw={'width_ratios': [1.35, 1]})
    x = np.arange(len(models_lbl))
    w = 0.25

    ax1.bar(x - w, c_plan, w, color='#CBD5E1', label='Planifié')
    ax1.bar(x,     c_mean, w, color=HEX_NAVY, label='Moyen')
    ax1.bar(x + w, c_q95,  w, color=HEX_TEAL, label='Q95')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_lbl, fontsize=8)
    ax1.set_ylabel('Coût hebdomadaire (k€)', color=HEX_SLATE)
    ax1.set_title('Coûts (Loi Uniforme)', color=HEX_NAVY, pad=8)
    ax1.set_ylim(min(c_plan) * 0.80, max(c_q95) * 1.12)
    ax1.grid(axis='y', linestyle='-', alpha=0.2)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(fontsize=7.5, frameon=False, loc='upper left')

    cols_r = [HEX_GREEN if r < 5 else (HEX_TEAL if r < 50 else HEX_RUST) for r in risk_u]
    bars = ax2.bar(x, risk_u, width=0.5, color=cols_r)
    for b, val in zip(bars, risk_u):
        ax2.text(b.get_x() + b.get_width() / 2, val + 2.5, f"{val:.1f}%", ha='center', va='bottom', fontsize=8, fontweight='bold', color=HEX_SLATE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models_lbl, fontsize=8)
    ax2.set_title('Risque de retard (%)', color=HEX_NAVY, pad=8)
    ax2.set_ylim(0, 115)
    ax2.grid(axis='y', linestyle='-', alpha=0.2)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig('fig_uniform.png', dpi=300)
    plt.close()


def plot_stress_test(df_unif, df_stress):
    models_lbl  = [m.replace(" (", "\n(") for m in df_unif['Modèle']]
    mean_unif   = df_unif['Moyen (€)'].values / 1000.0
    mean_stress = df_stress['Moyen (€)'].values / 1000.0

    fig, ax = plt.subplots(figsize=(5.8, 3.6), dpi=300)
    x = np.arange(len(models_lbl))
    w = 0.34

    b1 = ax.bar(x - w / 2, mean_unif, width=w, color=HEX_NAVY, label='Loi Uniforme (nominale)')
    b2 = ax.bar(x + w / 2, mean_stress, width=w, color=HEX_RUST, label='Stress-Test Bêta(3,1)')

    for b, val in zip(b1, mean_unif):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val:.1f}k", ha='center', va='bottom', fontsize=7.8, color=HEX_NAVY, fontweight='bold')
    for b, val in zip(b2, mean_stress):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val:.1f}k", ha='center', va='bottom', fontsize=7.8, color=HEX_RUST, fontweight='bold')

    # Annotation dynamique sur le meilleur modèle en stress-test
    best_idx = int(np.argmin(mean_stress))
    delta_eur = (mean_stress[best_idx] - mean_unif[best_idx]) * 1000
    y_max = max(mean_stress) * 1.15
    ax.annotate(
        f"Meilleur en stress-test\n(+{delta_eur:.0f} € seulement)",
        xy=(best_idx + w / 2, mean_stress[best_idx] + 0.8),
        xytext=(max(0, best_idx - 1.1), y_max * 0.90),
        arrowprops=dict(arrowstyle='->', color=HEX_GREEN, lw=1.2),
        fontsize=8, fontweight='bold', color=HEX_GREEN
    )

    ax.set_ylabel('Coût total moyen simulé (k€)', color=HEX_SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(models_lbl, fontsize=8.8)
    ax.set_ylim(min(mean_unif) * 0.80, y_max)
    ax.grid(axis='y', linestyle='-', alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=8.2, frameon=False, loc='upper left')

    plt.tight_layout()
    plt.savefig('fig_stress.png', dpi=300)
    plt.close()


def plot_daily_diagnostic(df_day_saa, df_day_r5):
    days_lbl = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6\n(Sam)', 'J7\n(Dim)']
    risk_saa = df_day_saa['Risque retard (%)'].values
    risk_r5  = df_day_r5['Risque retard (%)'].values

    fig, ax = plt.subplots(figsize=(5.8, 3.4), dpi=300)
    x = np.arange(len(J))
    w = 0.36

    ax.bar(x - w / 2, risk_saa, width=w, color=HEX_RUST, alpha=0.88, label='SAA (LHS 50)')
    ax.bar(x + w / 2, risk_r5,  width=w, color=HEX_NAVY, label='Robuste (Γ=5)')

    # Annotations dynamiques sur les pics de risque
    idx_saa = int(np.argmax(risk_saa))
    spec_saa = df_day_saa.loc[idx_saa, 'Spécialité']
    ax.annotate(
        f"{spec_saa} ({risk_saa[idx_saa]:.1f}%)\nCO={CO.get(spec_saa, 0)}€ vs ρ={RHO:.0f}€",
        xy=(idx_saa - w / 2, risk_saa[idx_saa]),
        xytext=(min(idx_saa + 0.8, 4.0), min(risk_saa[idx_saa] + 2, 76)),
        arrowprops=dict(arrowstyle='->', color=HEX_RUST, lw=1.1),
        fontsize=7.8, fontweight='bold', color=HEX_RUST
    )

    idx_r5 = int(np.argmax(risk_r5))
    spec_r5 = df_day_r5.loc[idx_r5, 'Spécialité']
    ax.annotate(
        f"{spec_r5} ({risk_r5[idx_r5]:.1f}%)\nPic résiduel Γ=5",
        xy=(idx_r5 + w / 2, risk_r5[idx_r5]),
        xytext=(min(idx_r5 + 0.8, 4.3), risk_r5[idx_r5] + 12),
        arrowprops=dict(arrowstyle='->', color=HEX_NAVY, lw=1.1),
        fontsize=7.8, fontweight='bold', color=HEX_NAVY
    )

    ax.set_ylabel('Probabilité de dépassement (%)', color=HEX_SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(days_lbl)
    ax.set_ylim(0, max(max(risk_saa), max(risk_r5)) * 1.22)
    ax.grid(axis='y', linestyle='-', alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=8.2, frameon=False, loc='upper right')

    plt.tight_layout()
    plt.savefig('fig_daily.png', dpi=300)
    plt.close()


def plot_convergence(df_conv):
    df_cmc = df_conv[df_conv['Méthode'] == 'CMC'].sort_values('|Ω|')
    df_lhs = df_conv[df_conv['Méthode'] == 'LHS'].sort_values('|Ω|')

    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=300)
    ax.plot(df_cmc['|Ω|'], df_cmc['Écart (%)'], marker='o', linewidth=2.0, color=HEX_RUST, linestyle='--', label='Monte-Carlo Classique (CMC)')
    ax.plot(df_lhs['|Ω|'], df_lhs['Écart (%)'], marker='s', linewidth=2.2, color=HEX_NAVY, label='Latin Hypercube Sampling (LHS)')

    for x_v, y_v in zip(df_cmc['|Ω|'], df_cmc['Écart (%)']):
        ax.text(x_v, y_v + 0.12, f"{y_v:.2f}%", ha='center', fontsize=8.2, color=HEX_RUST, fontweight='bold')
    for x_v, y_v in zip(df_lhs['|Ω|'], df_lhs['Écart (%)']):
        ax.text(x_v, y_v - 0.22, f"{y_v:.2f}%", ha='center', fontsize=8.2, color=HEX_NAVY, fontweight='bold')

    ax.set_xlabel("Nombre de scénarios d'entraînement |Ω|", color=HEX_SLATE)
    ax.set_ylabel('Écart In-Sample vs Out-of-Sample (%)', color=HEX_SLATE)
    ax.set_xticks(sorted(df_conv['|Ω|'].unique()))
    ax.set_ylim(0, max(df_conv['Écart (%)']) * 1.25)
    ax.grid(axis='y', linestyle='-', alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc='upper right')

    plt.tight_layout()
    plt.savefig('fig_convergence.png', dpi=300)
    plt.close()


# ==========================================================
# 4. EXÉCUTION COMPLÈTE (SOLVEURS + SIMULATIONS + GRAPHIQUES)
# ==========================================================
if __name__ == "__main__":
    print("Résolution des modèles en cours...")
    plan_saa  = solve_stochastic_saa(n_scenarios=50, sampling_method="LHS")
    plan_rob3 = solve_robust_bertsimas_sim(Gamma=3.0)
    plan_rob5 = solve_robust_bertsimas_sim(Gamma=5.0)
    plan_rob8 = solve_robust_bertsimas_sim(Gamma=8.0)

    models = [
        ("SAA (LHS 50)", plan_saa),
        ("Robuste (Γ=3)", plan_rob3),
        ("Robuste (Γ=5)", plan_rob5),
        ("Robuste (Γ=8)", plan_rob8),
    ]

    # --- A. Loi Uniforme vs Stress-Test ---
    res_unif, res_stress = [], []
    for name, pl in models:
        s_u, _ = evaluate_plan(pl, xi_unif, name)
        s_s, _ = evaluate_plan(pl, xi_stress, name)
        res_unif.append(s_u)
        res_stress.append(s_s)

    df_unif   = pd.DataFrame(res_unif)
    df_stress = pd.DataFrame(res_stress)

    print("\n=== 1. VALIDATION HORS-ÉCHANTILLON (LOI UNIFORME) ===")
    print(df_unif.to_string(index=False))

    print("\n=== 2. STRESS-TEST HORS-DISTRIBUTION (LOI BÊTA ASYMÉTRIQUE) ===")
    print(df_stress.to_string(index=False))

    # --- B. Diagnostic jour par jour ---
    _, df_day_saa = evaluate_plan(plan_saa, xi_unif)
    _, df_day_r5  = evaluate_plan(plan_rob5, xi_unif)

    print("\n=== 3A. DIAGNOSTIC JOUR PAR JOUR : SAA (LHS 50) ===")
    print(df_day_saa.to_string(index=False))

    print("\n=== 3B. DIAGNOSTIC JOUR PAR JOUR : ROBUSTE (Γ=5) ===")
    print(df_day_r5.to_string(index=False))

    # --- C. Convergence CMC vs LHS ---
    conv_rows = []
    for method in ["CMC", "LHS"]:
        for n_sc in [10, 20, 50]:
            pl = solve_stochastic_saa(n_scenarios=n_sc, sampling_method=method)
            s_u, _ = evaluate_plan(pl, xi_unif)
            conv_rows.append({
                'Méthode': method,
                '|Ω|': n_sc,
                'In-Sample Z_SAA (€)': round(pl['obj_val'], 1),
                'Out-of-Sample (€)': s_u['Moyen (€)'],
                'Écart (%)': round((s_u['Moyen (€)'] - pl['obj_val']) / pl['obj_val'] * 100, 2)
            })
    df_conv = pd.DataFrame(conv_rows)

    print("\n=== 4. CONVERGENCE SAA : CMC vs LHS ===")
    print(df_conv.to_string(index=False))

    # --- D. Génération automatique des 5 graphiques ---
    print("\nGénération des 5 graphiques...")
    plot_data_overview()
    plot_uniform_results(df_unif)
    plot_stress_test(df_unif, df_stress)
    plot_daily_diagnostic(df_day_saa, df_day_r5)
    plot_convergence(df_conv)
    print("Terminé : fig_data.png, fig_uniform.png, fig_stress.png, fig_daily.png, fig_convergence.png")