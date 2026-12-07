import pandas as pd
import numpy as np
from scipy.stats import qmc
import gurobipy as gp
from gurobipy import GRB

# ==========================================
# 1. CHARGEMENT DES DONNÉES
# ==========================================
file_path = "Projet surgery\surgery_data.xlsx"
df_patients = pd.read_excel(file_path, sheet_name='Patients')
df_specs = pd.read_excel(file_path, sheet_name='Specialties')

I = df_patients.index.tolist()
S = df_specs['names'].tolist()
J = list(range(1, 8))

t = df_patients['Est. duration (h)'].to_dict()
delta = df_patients['Max. overtime (h)'].to_dict()
req_s = df_patients['Specialty'].to_dict()

CF = df_specs.set_index('names')['fixed cost'].to_dict()
CO = df_specs.set_index('names')['overtime cost (per h)'].to_dict()

gamma = {j: 1.0 for j in J}
gamma[6] = 1.25  # Samedi
gamma[7] = 1.80  # Dimanche

H = 8.0          # Capacité standard (h)
O_max = 2.0      # Plafond légal d'heures sup (h)
RHO = 2000.0     # Pénalité unitaire de dépassement non planifié (€/h)

# ==========================================
# 2. MODÈLE ROBUSTE (Bertsimas & Sim dualisé)
# ==========================================
def solve_robust_bertsimas_sim(Gamma=3.0, env=None, time_limit=60):
    """
    Résout la contrepartie robuste linéarisée (Bertsimas & Sim).
    - Gamma = 0 : modèle nominal (déterministe)
    - Gamma >= max(|I_s|) : modèle de Soyster (pire cas absolu)
    """
    m = gp.Model("Robust_Bertsimas_Sim", env=env) if env else gp.Model("Robust_Bertsimas_Sim")
    m.setParam('OutputFlag', 0)
    m.setParam('TimeLimit', time_limit)

    # Variables de 1ère étape (planification)
    x = m.addVars(I, J, vtype=GRB.BINARY, name="x")
    y = m.addVars(J, S, vtype=GRB.BINARY, name="y")
    o = m.addVars(J, S, lb=0.0, name="o")

    # Variables duales de Bertsimas & Sim (continues >= 0)
    q = m.addVars(J, S, lb=0.0, name="q")
    r = m.addVars(I, J, lb=0.0, name="r")

    # Fonction objectif : coût fixe + heures supplémentaires planifiées
    obj = gp.quicksum(
        gamma[j] * (CF[s] * y[j, s] + CO[s] * o[j, s])
        for j in J for s in S
    )
    m.setObjective(obj, GRB.MINIMIZE)

    # Contraintes (1) et (3) : Assignation unique et cohérence patient-spécialité
    for i in I:
        m.addConstr(gp.quicksum(x[i, j] for j in J) == 1, name=f"assign_{i}")
        for j in J:
            m.addConstr(x[i, j] <= y[j, req_s[i]], name=f"coherence_{i}_{j}")

    # Contraintes (2) et (4) : Exclusivité de la salle et limite légale d'heures sup
    for j in J:
        m.addConstr(gp.quicksum(y[j, s] for s in S) <= 1, name=f"excl_{j}")
        for s in S:
            m.addConstr(o[j, s] <= O_max * y[j, s], name=f"ot_limit_{j}_{s}")

    # Contraintes de capacité robustes dualisées
    for s in S:
        I_s = [i for i in I if req_s[i] == s]
        for j in J:
            # Somme des durées nominales + marge de protection dualisée <= H*y + o
            m.addConstr(
                gp.quicksum(t[i] * x[i, j] for i in I_s)
                + Gamma * q[j, s]
                + gp.quicksum(r[i, j] for i in I_s)
                <= H * y[j, s] + o[j, s],
                name=f"robust_cap_{j}_{s}"
            )
            # Contraintes duales par patient
            for i in I_s:
                m.addConstr(
                    q[j, s] + r[i, j] >= delta[i] * x[i, j],
                    name=f"dual_{i}_{j}_{s}"
                )

    m.optimize()

    if m.SolCount == 0:
        print(f"Aucune solution trouvée pour Gamma = {Gamma}.")
        return None

    # Extraction du planning optimal
    plan = {
        'Gamma': Gamma,
        'obj_val': m.ObjVal,
        'y': {j: s for j in J for s in S if y[j, s].X > 0.5},
        'o': {j: o[j, s].X for j in J for s in S if y[j, s].X > 0.5},
        'x': {i: j for i in I for j in J if x[i, j].X > 0.5},
    }
    return plan

# ==========================================
# 3. EXÉCUTION
# ==========================================
if __name__ == "__main__":
    env = None

    GAMMA = 3.0
    plan_rob = solve_robust_bertsimas_sim(Gamma=GAMMA, env=env)

    if plan_rob:
        print(f"Coût optimal Robuste (Gamma = {GAMMA}) : {plan_rob['obj_val']:,.2f} €")
        for j in J:
            spec = plan_rob['y'].get(j, "FERMÉ")
            ot = plan_rob['o'].get(j, 0.0)
            print(f"  Jour {j} | Spécialité : {spec:<10} | Heures sup planifiées : {ot:.2f} h")