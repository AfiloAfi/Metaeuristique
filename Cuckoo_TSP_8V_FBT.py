import random 
import numpy as np
import time
import statistics
import matplotlib.pyplot as plt

# === Paramètres du problème et de l'algorithme ===
POP_SIZE = 20
MAX_GEN = 500
PA = 0.25
ALPHA = 1.0
LAMBDA = 1.5
num_runs = 30

# === Données du TSP ===
DIST = [
    [0, 120, 230, 340, 210, 400, 320, 290],
    [120, 0, 150, 280, 300, 420, 310, 260],
    [230, 150, 0, 190, 220, 350, 270, 310],
    [340, 280, 190, 0, 160, 200, 180, 150],
    [210, 300, 220, 160, 0, 170, 140, 200],
    [400, 420, 350, 200, 170, 0, 130, 180],
    [320, 310, 270, 180, 140, 130, 0, 120],
    [290, 260, 310, 150, 200, 180, 120, 0]
]
villes = ["Casa", "Tanger", "Rabat", "Larache", "Merr", "Fès", "Meknès", "Agadir"]
N = len(villes)

# === Fonctions de base ===
def cost(tour):
    indices = [villes.index(v) for v in tour]
    return sum(DIST[indices[i]][indices[(i + 1) % N]] for i in range(N))

def levy_flight_custom(n, lambda_=1.5):
    return [random.uniform(1, 10) ** (-lambda_) for _ in range(n)]

def generate_initial_solution():
    return random.sample(range(N), N)

def forward_with_levy(solution, alpha=1.0, lambda_=1.5):
    steps = levy_flight_custom(len(solution), lambda_)
    return [x + alpha * step for x, step in zip(solution, steps)]

def backward_to_permutation(real_vector):
    min_val = min(real_vector)
    ranks = [None] * len(real_vector)

    # Étape 1 : attribuer 0 à la plus petite valeur
    for i, val in enumerate(real_vector):
        if val == min_val:
            ranks[i] = 0
            break

    # Étape 2 : classer les autres valeurs en décroissant, rangs 1, 2, ...
    indexed = [(i, val) for i, val in enumerate(real_vector) if val != min_val]
    sorted_desc = sorted(indexed, key=lambda x: x[1], reverse=True)

    for rank, (idx, _) in enumerate(sorted_desc, start=1):
        ranks[idx] = rank

    # Vérifier et corriger les doublons si nécessaire
    seen = set()
    duplicates = []
    for i, val in enumerate(ranks):
        if val in seen:
            duplicates.append(i)
        else:
            seen.add(val)

    missing = list(set(range(len(real_vector))) - seen)
    random.shuffle(missing)
    for i, idx in enumerate(duplicates):
        ranks[idx] = missing[i]

    # Utiliser les rangs comme indices pour former une permutation de villes
    return [villes[r] for r in ranks]

def format_tour(tour):
    return " → ".join(tour + [tour[0]])

# === Statistiques globales ===
all_costs = []
all_times = []
all_convergences = []

# === Multi-exécution ===
for run in range(num_runs):
    start = time.time()

    # Initialisation population
    population = [[villes[i] for i in generate_initial_solution()] for _ in range(POP_SIZE)]
    fitness = [cost(sol) for sol in population]
    best_tour = population[np.argmin(fitness)]
    best_cost = min(fitness)
    convergence = [best_cost]

    for gen in range(1, MAX_GEN + 1):
        print(f"\n========= Génération {gen} =========")

        # Sélectionner un nid i aléatoirement
        i = random.randint(0, POP_SIZE - 1)
        xi = population[i]
        xi_indices = [villes.index(v) for v in xi]

        print(f"\n Solution initiale (indices): {xi_indices}")
        print(f" Solution initiale (villes): {xi}")

        # Générer nouvelle solution par Lévy flight
        z = forward_with_levy(xi_indices, ALPHA, LAMBDA)
        print(f" Vecteur réel après Lévy : {np.round(z, 3).tolist()}")

        # Convertir en permutation
        x_new = backward_to_permutation(z)
        f_new = cost(x_new)

        print(f" Solution finale (villes): {x_new}")
        print(f" Coût de la tournée: {f_new}")

        # Choisir un nid j aléatoirement
        j = random.randint(0, POP_SIZE - 1)
        print(f" Nid j choisi : {j} | Coût actuel : {fitness[j]}")

        # Remplacer si meilleur
        if f_new < fitness[j]:
            population[j] = x_new
            fitness[j] = f_new
            print(f" Remplacement effectué : Nid {j} remplacé.")
        else:
            print(" Pas de remplacement : solution mutée moins bonne.")

        # Abandonner une fraction Pa des pires nids
        abandon_count = int(PA * POP_SIZE)
        worst_indices = np.argsort(fitness)[-abandon_count:]

        print(f"\n Abandon de {abandon_count} pires nids")

        for k in worst_indices:
            old = {"sol": population[k], "cost": fitness[k]}
            new_indices = generate_initial_solution()
            z = forward_with_levy(new_indices, ALPHA, LAMBDA)
            new_solution = backward_to_permutation(z)
            new_c = cost(new_solution)
            population[k] = new_solution
            fitness[k] = new_c
            print(f"Nid {k} (ancien coût {old['cost']}) → Nouveau nid (coût {new_c})")

        # Mise à jour du meilleur
        current_best = min(fitness)
        if current_best < best_cost:
            best_cost = current_best
            best_tour = population[np.argmin(fitness)]
            print(f"\nNouveau meilleur coût trouvé !")
            print(f"  Tournée : {format_tour(best_tour)}")
            print(f"  Coût : {best_cost}")

        convergence.append(best_cost)

    # === Résultat final ===
    print("\n===============================")
    print("Résultat final : Meilleure tournée trouvée")
    print(f"  Tournée : {format_tour(best_tour)}")
    print(f"  Coût total : {best_cost}")
    print("===============================\n")

    end = time.time()
    all_costs.append(best_cost)
    all_times.append(end - start)
    all_convergences.append(convergence)

    print(f" Run {run + 1} terminé :")
    print(f"  ➤ Meilleure tournée : {format_tour(best_tour)}")
    print(f"  ➤ Coût : {best_cost}")
    print(f"  ➤ Temps : {end - start:.3f} s\n")

# === Statistiques finales ===
print("\n Résumé sur", num_runs, "exécutions :")
print(f"  ➤ Meilleur coût : {min(all_costs)}")
print(f"  ➤ Coût moyen    : {sum(all_costs)/num_runs:.2f}")
print(f"  ➤ Écart-type    : {statistics.stdev(all_costs):.2f}")
print(f"  ➤ Temps moyen   : {sum(all_times)/num_runs:.3f} s")

# === Courbe moyenne de convergence ===
moy_convergence = [sum(gen)/num_runs for gen in zip(*all_convergences)]
plt.plot(moy_convergence, label="Convergence moyenne")
plt.xlabel("Générations")
plt.ylabel("Coût")
plt.title("Courbe moyenne de convergence du Cuckoo Search")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
