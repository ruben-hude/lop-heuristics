import pandas as pd
import gurobipy as gp
from gurobipy import GRB

# ==========================================
# 1. Chargement des données
# ==========================================
file_path = "Projet surgery\surgery_data.xlsx"
df_patients = pd.read_excel(file_path, sheet_name='Patients')
df_specialties = pd.read_excel(file_path, sheet_name='Specialties')

# Préparation des ensembles
n_patients = len(df_patients)
I = list(range(n_patients)) # i = 0...n-1
J = list(range(1, 8))       # j = 1...7
S = list(range(1, 6))       # s = 1...5

# Préparation des paramètres
# t_i : Durée attendue de l'opération
t = df_patients['Est. duration (h)'].tolist()

# Spécialité requise pour chaque patient (conversion pour correspondre à S = 1...5)
# Dans le fichier excel, 'Spec. ID' va de 0 à 4. On ajoute 1.
patient_spec = [spec_id + 1 for spec_id in df_patients['Spec. ID'].tolist()]

# c_js : Coût fixe par spécialité
c_s = df_specialties['fixed cost'].tolist()
c = {}
for s_idx in range(5):
    s = s_idx + 1
    for j in J:
        c[(j, s)] = c_s[s_idx]

# ==========================================
# 2. Création du modèle Gurobi
# ==========================================
model = gp.Model("PlanificationBloc_Image")

# Variables
# x_ij = 1 si le patient i est opéré le jour j
x = model.addVars(I, J, vtype=GRB.BINARY, name="x")

# y_js = 1 si la spécialité s est organisée le jour j
y = model.addVars(J, S, vtype=GRB.BINARY, name="y")

# ==========================================
# 3. Fonction Objectif
# ==========================================
# Min Z = Somme(j=1..5) c_js*y_js + Somme(c_6s*y_6s*1.25) + Somme(c_7s*y_7s*1.8)
obj_expr = gp.quicksum(c[(j, s)] * y[j, s] for j in range(1, 6) for s in S) \
         + gp.quicksum(c[(6, s)] * 1.25 * y[6, s] for s in S) \
         + gp.quicksum(c[(7, s)] * 1.80 * y[7, s] for s in S)

model.setObjective(obj_expr, GRB.MINIMIZE)

# ==========================================
# 4. Contraintes
# ==========================================

# 1. Chaque patient opéré une seule fois : sum_{j=1..7} x_ij = 1
for i in I:
    model.addConstr(gp.quicksum(x[i, j] for j in J) == 1, name=f"assign_p{i}")

# 2. Une seule spécialité max par jour : sum_{s=1..5} y_js <= 1
for j in J:
    model.addConstr(gp.quicksum(y[j, s] for s in S) <= 1, name=f"max_one_spec_day{j}")

# 3. Capacité max de 8h par jour : sum_{i=1..n} t_i * x_ij <= 8
for j in J:
    model.addConstr(gp.quicksum(t[i] * x[i, j] for i in I) <= 8, name=f"max_time_day{j}")

# 4. Cohérence Patient-Spécialité : x_ij <= y_js_requis
for i in I:
    s_req = patient_spec[i]
    for j in J:
        model.addConstr(x[i, j] <= y[j, s_req], name=f"link_p{i}_d{j}")

# ==========================================
# 5. Résolution
# ==========================================
# model.setParam('OutputFlag', 0) # Décommenter pour masquer les logs Gurobi
model.optimize()

if model.status == GRB.OPTIMAL:
    print(f"\nCoût Optimal : {model.ObjVal:.2f} €\n")
    
    for j in J:
        opened_s = None
        for s in S:
            if y[j, s].x > 0.5:
                opened_s = s
                break
        
        if opened_s:
            day_cost = c[(j, opened_s)]
            if j == 6: day_cost *= 1.25
            if j == 7: day_cost *= 1.8
            
            day_time = sum(t[i] for i in I if x[i, j].x > 0.5)
            spec_name = df_specialties['names'].iloc[opened_s - 1]
            print(f"Jour {j} | Spécialité: {spec_name} | Coût: {day_cost} € | Temps total: {day_time:.2f} h")
        else:
            print(f"Jour {j} | FERMÉ")
else:
    print("Le problème n'a pas de solution optimale.")