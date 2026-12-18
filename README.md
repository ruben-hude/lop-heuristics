# lop-heuristics

Heuristiques pour le **Linear Ordering Problem (LOP)** : une recherche locale itérée (ILS) et un algorithme génétique (GA), comparés dans un benchmark à temps égal.

## Le problème

Étant donnée une matrice carrée `M` de taille n, on cherche une permutation `p` des indices `0..n-1` qui **maximise** :

```
f(p) = somme_{i<j} M[p_i, p_j]
```

Autrement dit, la somme du triangle supérieur strict de `M` réordonnée selon `p`. En Python : `np.triu(M[np.ix_(p, p)], k=1).sum()`.

## Structure du dépôt

| Fichier ou dossier | Rôle |
|---|---|
| `lop.py` | Code commun : chargement des instances, objectif, recherches locales, perturbations. |
| `ils.py` | Recherche locale itérée (`ils`). |
| `ga.py` | Algorithme génétique (`genetic_algorithm`). |
| `experiences/Benchmark.py` | Lance ILS et GA sur un groupe d'instances et écrit un CSV dans `resultats/`. |
| `experiences/Comparateur.py` | Calcule les écarts à la référence à partir du CSV du benchmark. |
| `experiences/Reglage.py` | Ablation des paramètres du GA, à temps égal, sur un sous-ensemble d'instances. |
| `experiences/Figures_rapport.py` | Génère les figures du rapport dans `figures/`. |
| `demos/` | Démos sur `instance_001` avec un graphe de convergence (`ILS_swap.py`, `ILS_insert2.0.py`, `ILS_insert.py`, `GA_demo.py`). |
| `tests/test_lop.py` | Tests unitaires. |
| `resultats/` | CSV de sortie des benchmarks et du réglage. |
| `figures/` | Figures PNG du rapport. |
| `rapport/main.tex` | Rapport (LaTeX). |
| `reference/` | Code du camarade (`projetlopgamodifié.py`), ignoré par git, jamais importé. |
| `instances/groupe_A|B|C/` | Instances (`instance_NNN.txt`) et `solutions.csv` (valeurs de référence). |
| `AGENTS.md` | Instructions pour les agents de code (commandes, conventions). |

### Fonctionnement

Toutes les méthodes suivent le même contrat : elles prennent une matrice, un générateur `numpy` (`rng`) et renvoient `(permutation, valeur, historique)`. Les graines sont donc contrôlables et les runs reproductibles.

**`lop.py`** fournit les briques communes :
- `load_instance` lit une instance (en-tête `n` optionnel, puis la matrice) ;
- `objective` calcule `f(p)` ;
- `local_search_adjacent` échange des éléments voisins tant que cela améliore ; c'est la recherche locale de l'ILS ;
- `local_search_insert` déplace chaque élément à sa meilleure position ; c'est celle du GA, beaucoup plus efficace (écart moyen d'environ 0,6 % à l'optimum contre 42 % pour l'échange adjacent, mesuré sur `instance_001` depuis une permutation aléatoire) ;
- `perturb_swap`, `perturb_insert`, `perturb_circulaire` modifient une solution pour l'ILS.

**`ils.py`** : à chaque itération, on perturbe la meilleure solution, on applique la recherche locale adjacente, puis on accepte le candidat seulement s'il améliore strictement la meilleure valeur. L'arrêt se fait par nombre d'itérations (`max_iter`) et/ou par temps (`time_limit`).

**`ga.py`** : algorithme génétique à population de permutations. Le comportement est décrit dans la fiche ci-dessous. Les paramètres par défaut reproduisent le portage fidèle du code de la version antérieure de votre camarade (`projetlopgamodifié.py`). Ce fichier est ignoré par git et n'est pas importé : il s'exécute à l'import et ne sert que de référence. Les variantes se sélectionnent par paramètre (`crossover`, `mutation`, `survivor_rate`, `initialisation`).

**`experiences/Benchmark.py`** lance chaque méthode de la liste `METHODES` sur chaque instance, avec le **même temps limite par run**. Les comparaisons sont donc à temps égal, pas à nombre d'itérations égal.

## Fiche : comportement de l'algorithme génétique

Cette fiche décrit le GA tel qu'il est implémenté dans `ga.py` (fonction `genetic_algorithm`). Chaque option est indiquée avec sa valeur par défaut.

### Problème et représentation
- Un individu est une permutation `p` des indices `0..n-1`. Sa valeur est `f(p) = sum_{i<j} M[p_i, p_j]`, à maximiser.
- La valeur d'un individu est calculée une seule fois, à sa création, et conservée avec lui. Le GA ne recalcule pas la population entière à chaque génération.

### Initialisation
- **Défaut (`initialisation="aleatoire"`)** : `population_size` permutations uniformes.
- **Option (`initialisation="gloutonne"`)** : une fraction `greedy_fraction` (0,5) de la population vient d'un tri décroissant sur `s_i = sum_j M[i,j] - sum_j M[j,i]`, avec un bruit gaussien d'écart-type `greedy_noise` (0,1) fois l'écart-type des `s_i`. Le bruit évite des copies identiques. Le reste de la population est aléatoire.

### Génération suivante
1. **Survie** (voir plus bas) : une partie de la population actuelle passe telle quelle.
2. **Immigrants** : `immigrant_rate` (0,1) de la population est remplacée par des permutations aléatoires, sans recherche locale.
3. **Enfants** : on les crée jusqu'à compléter la population. Un enfant identique à un individu déjà présent dans la nouvelle génération est écarté.

### Sélection des parents
- Tournoi de taille `tournament_size` (3) : on tire 3 individus au hasard, le meilleur est choisi. Deux parents sont tirés indépendamment pour chaque enfant.

### Croisement
- Avec probabilité `crossover_rate` (0,9), deux enfants sont produits. Sinon, les enfants sont des copies des parents.
- **OX (défaut, `crossover="ox"`)** : on copie un segment aléatoire de positions du premier parent, puis on complète avec les éléments manquants dans l'ordre du second parent.
- **PPX alterné (`crossover="ppx"`)** : on parcourt les deux parents avec leur propre pointeur. À tour de rôle, on prend le prochain gène non utilisé du premier parent, puis du second. Chaque parent garde ainsi son ordre relatif dans l'enfant. Le second enfant commence par le second parent.

### Mutation
- Avec probabilité `mutation_rate` (0,3), on applique entre 1 et 3 mouvements.
- **Insertion (défaut, `mutation="insert"`)** : un élément est déplacé vers une position aléatoire.
- **Bloc (`mutation="bloc"`)** : un bloc contigu de 2 à `max(2, n/10)` éléments est déplacé vers une position aléatoire.

### Recherche locale
- Appliquée à une fraction `local_search_rate` des enfants (défaut 0,02 pour le portage fidèle).
- `ls_neighborhood="insert"` (défaut) : chaque élément est déplacé à sa meilleure position, jusqu'à ce qu'aucun déplacement n'améliore. `"adjacent"` : échanges de voisins.

### Survie (remplacement)
- **Défaut (`survivor_rate=None`)** : les `elite_size` (2) meilleurs passent, le reste est remplacé par des enfants et des immigrants.
- **Option (`survivor_rate` dans ]0, 1[)** : les `elite_size` meilleurs survivent toujours. Le reste des survivants est tiré sans remise, jusqu'à `survivor_rate × population_size` individus. La probabilité suit un rang linéaire : si `r` est le rang d'un non-élite (0 = le meilleur des non-élites) et `N` leur nombre, sa probabilité est `(s - 2(s-1) r/(N-1)) / N`, avec `s = selection_pressure` dans [1, 2]. À `s = 1`, le tirage est uniforme ; à `s = 2`, le moins bon des non-élites n'a aucune chance.

### Arrêt
- Par `time_limit` (en secondes) et/ou `generations`. Le benchmark utilise `time_limit`, pour comparer à temps égal.

### Paramètres
| Paramètre | Portage fidèle (`GA_Insert`) | `GA_Ameliore` |
|---|---|---|
| `population_size` | 1200 | 50 |
| `local_search_rate` | 0,02 | 0,2 |
| `elite_size` | 2 | 1 |
| Autres (croisement, mutation, survie, initialisation, immigrants, tournoi) | valeurs par défaut | valeurs par défaut |

`GA_Ameliore` retient la taille de population et le taux de recherche locale de la grille de l'ablation, ainsi qu'une élite de 1 au lieu de 2. Les autres options (PPX, bloc, survie pondérée, initialisation gloutonne) ne sont pas significativement meilleures sur la base retenue, donc elles restent à leur valeur par défaut. Les valeurs par défaut de `genetic_algorithm` ne changent pas : `GA_Insert` reste le portage fidèle.

### Protocole d'évaluation
- Mesure : écart en % entre le meilleur score et `Bounds_min`, pris comme référence.
- Comparaison à temps égal (`time_limit`), graines `42 + r` pour le run `r`.
- Réglage (`experiences/Reglage.py`) : chaque configuration ne change qu'un facteur. La grille (taille de population × taux de recherche locale) est lancée sur les 5 premières instances des groupes B et C, à 1 s, avec 2 runs. Les autres facteurs sont ensuite testés sur la base retenue, à 1 s et 5 runs.

### Résultats de l'ablation (groupes B et C, 5 premières instances de chaque, 1 s)
| Configuration | Écart moyen à la référence | Références atteintes |
|---|---|---|
| Grille, 2 runs : taille 50, ls 0,2 | 0,0001 % | 18 / 20 |
| Grille, 2 runs : taille 1200, ls 0,02 (portage fidèle) | 0,0052 % | 8 / 20 |
| Base retenue, 5 runs : taille 50, ls 0,2 | 0,0017 % | 36 / 50 |
| + PPX alterné | 0,0026 % | 28 / 50 |
| + mutation bloc | 0,0016 % | 40 / 50 |
| + survie pondérée (s = 1,5) | 0,0016 % | 38 / 50 |
| + survie pondérée (s = 2) | 0,0014 % | 40 / 50 |
| + initialisation gloutonne | 0,0017 % | 42 / 50 |

Lecture : les écarts sont très petits et le bruit (2 à 5 runs) est du même ordre de grandeur que les différences. Seul le PPX alterné est nettement moins bon. Les autres options ne sont pas retenues par défaut, faute d'un gain net. Ce point reste à confirmer sur des instances plus difficiles ou un budget plus court.

### Limites
- Le groupe A est saturé : le portage fidèle atteint la référence sur les 10 premières instances à 5 s. Il ne sert pas à départager les variantes.
- À 1 s, la référence est atteinte sur la plupart des instances de B et C. Pour mesurer un gain réel, il faut des budgets plus courts ou des instances plus grandes.

## Installation

Il n'y a pas de fichier de dépendances. Il faut :

```bash
pip install numpy pandas matplotlib
```

- `numpy` : indispensable.
- `pandas` : seulement pour `Comparateur.py`.
- `matplotlib` : seulement pour les démos.

Testé avec Python 3.14, numpy 2.3 et pandas 2.3.

## Utilisation

Toutes les commandes se lancent depuis la racine du dépôt, quel que soit le répertoire courant pour les chemins d'instances (ils sont calculés à partir du fichier).

### 1. Tests

```bash
python3 -m unittest discover -s tests
```

À lancer après toute modification de `lop.py`, `ils.py` ou `ga.py`. Les tests se trouvent dans `tests/`.

### 2. Démos

```bash
python3 demos/ILS_swap.py
python3 demos/ILS_insert2.0.py
python3 demos/ILS_insert.py
python3 demos/GA_demo.py
```

Chaque démo affiche la meilleure valeur et son temps d'exécution, puis ouvre un graphe de convergence. Sans écran, on peut définir `MPLBACKEND=Agg` pour ne pas ouvrir de fenêtre.

`ILS_insert.py` utilise la perturbation circulaire (malgré son nom) ; `ILS_insert2.0.py` utilise la perturbation par insertion.

### 3. Benchmark

```bash
python3 experiences/Benchmark.py [options]
```

| Option | Défaut | Description |
|---|---|---|
| `--groupe` | `A` | Groupe d'instances : `A`, `B` ou `C`. |
| `--temps` | `5` | Temps limite par run, en secondes. |
| `--runs` | `5` | Nombre de runs par instance et par méthode. |
| `--seed` | `42` | Graine de base ; le run `r` utilise `seed + r`. |
| `--methodes` | toutes | Noms exacts des méthodes à lancer, par exemple `--methodes GA_Insert "ILS_Swap (k=1)"`. |
| `--max-instances` | toutes | Ne garder que les N premières instances du groupe. |
| `--workers` | moitié des cœurs | Runs exécutés en parallèle. Chaque run garde son temps limite, donc la comparaison reste à temps égal. |
| `--sortie` | `resultats/resultats_benchmark.csv` | Fichier de sortie. |

Méthodes disponibles : `ILS_Swap (k=1)`, `ILS_Swap (k=4)`, `ILS_Insert (k=1)`, `ILS_Insert (k=4)`, `ILS_Circulaire (k=1)`, `GA_Insert` (portage fidèle), `GA_Adjacent`, `GA_Ameliore` (taille 50, recherche locale sur 20 % des enfants).

Le benchmark affiche, pour chaque instance et méthode, le meilleur score, le score moyen, l'écart-type et le temps moyen. Il écrit aussi un CSV séparé par `;`, avec les colonnes `Instance`, `Methode`, `Meilleur_Score`, `Score_Moyen`, `Ecart_Type`, `Temps_Moyen_s` et `Famille` (`ILS` ou `GA`).

**Durée** : avec les valeurs par défaut sur le groupe A (50 instances, 7 méthodes, 5 runs, 5 s), comptez environ 2 h 30. Pour un essai rapide :

```bash
python3 experiences/Benchmark.py --temps 0.2 --runs 1
```

qui prend environ une minute.

### 3 bis. Réglage du GA (ablation)

```bash
python3 experiences/Reglage.py [options]
```

| Option | Défaut | Description |
|---|---|---|
| `--groupes` | `B C` | Groupes d'instances. |
| `--n` | `5` | Nombre de premières instances par groupe. |
| `--temps` | `1` | Temps limite par run, en secondes. |
| `--runs` | `2` | Runs par instance et configuration. |
| `--base` | `{}` | Paramètres communs à toutes les configurations, en JSON, par exemple `'{"population_size": 50, "local_search_rate": 0.2}'`. |
| `--filtre` | toutes | Ne lance que les configurations dont le nom contient un de ces textes. |
| `--workers` | moitié des cœurs | Processus en parallèle. |
| `--sortie` | `resultats/resultats_reglage.csv` | Fichier de sortie (`;`). |

Le fichier de sortie contient une ligne par run. Le temps limite est fixé par run, donc la parallélisation n'altère pas la comparaison si le nombre de processus reste raisonnable.

### 4. Comparaison

```bash
python3 experiences/Comparateur.py
```

Lit `resultats/resultats_benchmark.csv` et les `solutions.csv` de tous les groupes. Pour chaque méthode, puis pour chaque famille, il affiche :
- `Gap_Meilleur_Moy` : écart moyen (%) du meilleur score à la référence ;
- `Gap_Score_Moy` : écart moyen (%) du score moyen à la référence ;
- `Temps_Moyen_s` ;
- `Nb_Optimums` : nombre d'instances où la référence est atteinte.

Un écart négatif signifie que la méthode dépasse la référence. Il faut donc lancer `experiences/Benchmark.py` avant `experiences/Comparateur.py`, avec le même groupe que celui qu'on veut analyser.

## Données

Format d'une instance (`instances/groupe_X/instance_NNN.txt`) : `n` sur la première ligne, puis `n` lignes de `n` entiers séparés par des espaces, virgules ou points-virgules. Le `#` introduit un commentaire.

`solutions.csv` (dans chaque groupe) contient `Problem,Bounds_min,Bounds_max`. Le comparateur considère `Bounds_min` comme la valeur de référence. Les `Bounds_max` sont vides (NaN) dans les fichiers fournis.

## Pour aller plus loin

- Le GA a des paramètres (taille de population, taux de mutation, recherche locale, etc.) qui se règlent dans `genetic_algorithm`. Les valeurs par défaut sont celles du portage fidèle du camarade. La variante `GA_Ameliore` est celle de la fiche ci-dessus.
- Pour ajouter une méthode au benchmark, il suffit d'ajouter une entrée à `METHODES` dans `experiences/Benchmark.py`, avec une fonction `(matrice, rng, temps_limite) -> valeur`.
