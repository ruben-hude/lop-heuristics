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
# 2. GÉNÉRATION DES SCÉNARIOS (CMC ou LHS)
# ==========================================
def generate_scenarios(n_scenarios, method="CMC", seed=43):
    """Génère les durées réalisées t_i^omega = t_i + xi_i^omega."""
    n_patients = len(I)
    if method == "CMC":
        rng = np.random.default_rng(seed)
        U = rng.uniform(0, 1, size=(n_scenarios, n_patients))
    elif method == "LHS":
        sampler = qmc.LatinHypercube(d=n_patients, seed=seed)
        U = sampler.random(n=n_scenarios)
    else:
        raise ValueError("Méthode non reconnue : choisir 'CMC' ou 'LHS'.")

    # Inversion de la loi uniforme sur [0, delta_i]
    t_omega = {
        (w, i): t[i] + U[w, idx] * delta[i]
        for w in range(n_scenarios)
        for idx, i in enumerate(I)
    }
    return t_omega

# ==========================================
# 3. MODÈLE STOCHASTIQUE (SAA)
# ==========================================
def solve_stochastic_saa(n_scenarios=50, sampling_method="LHS", env=None, time_limit=60):
    t_omega = generate_scenarios(n_scenarios, method=sampling_method)
    Omega = range(n_scenarios)

    # Création du modèle 
    m = gp.Model("Stochastic_SAA", env=env) if env else gp.Model("Stochastic_SAA")
    m.setParam('OutputFlag', 0)
    m.setParam('TimeLimit', time_limit)

    # Variables
    x = m.addVars(I, J, vtype=GRB.BINARY, name="x")
    y = m.addVars(J, S, vtype=GRB.BINARY, name="y")
    o = m.addVars(J, S, lb=0.0, name="o")
    u = m.addVars(Omega, J, S, lb=0.0, name="u")

    # Fonction objectif : Z_SAA
    cost_stage1 = gp.quicksum(
        gamma[j] * (CF[s] * y[j, s] + CO[s] * o[j, s])
        for j in J for s in S
    )
    cost_stage2 = (1.0 / n_scenarios) * gp.quicksum(
        gamma[j] * RHO * u[w, j, s]
        for w in Omega for j in J for s in S
    )
    m.setObjective(cost_stage1 + cost_stage2, GRB.MINIMIZE)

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

    # Contrainte de capacité stochastique par scénario
    for s in S:
        I_s = [i for i in I if req_s[i] == s]
        for j in J:
            for w in Omega:
                m.addConstr(
                    gp.quicksum(t_omega[w, i] * x[i, j] for i in I_s)
                    <= H * y[j, s] + o[j, s] + u[w, j, s],
                    name=f"cap_{w}_{j}_{s}"
                )

    m.optimize()

    if m.SolCount == 0:
        print("Aucune solution trouvée.")
        return None

    # Extraction du planning optimal
    plan = {
        'obj_val': m.ObjVal,
        'y': {j: s for j in J for s in S if y[j, s].X > 0.5},
        'o': {j: o[j, s].X for j in J for s in S if y[j, s].X > 0.5},
        'x': {i: j for i in I for j in J if x[i, j].X > 0.5},
    }
    return plan

# ==========================================
# 4. EXÉCUTION
# ==========================================
if __name__ == "__main__":
    env = None

    plan_saa = solve_stochastic_saa(n_scenarios=50, sampling_method="LHS", env=env)

    if plan_saa:
        print(f"Coût objectif SAA (Z_SAA) : {plan_saa['obj_val']:,.2f} €")
        for j in J:
            spec = plan_saa['y'].get(j, "FERMÉ")
            ot = plan_saa['o'].get(j, 0.0)
            print(f"  Jour {j} | Spécialité : {spec:<10} | Heures sup planifiées : {ot:.2f} h")