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

# === Fonctions de base ===

def generate_distance_matrix(N):
    """ Génère une matrice de distances symétrique avec 0 sur la diagonale """
    dist = [[0 if i == j else random.randint(100, 500) for j in range(N)] for i in range(N)]
    for i in range(N):
        for j in range(i+1, N):
            dist[j][i] = dist[i][j]
    return dist

def cost(tour, villes, DIST):
    N = len(villes)
    indices = [villes.index(v) for v in tour]
    return sum(DIST[indices[i]][indices[(i + 1) % N]] for i in range(N))

def levy_flight_custom(n, lambda_=1.5):
    return [random.uniform(1, 10) ** (-lambda_) for _ in range(n)]

def generate_initial_solution(N):
    return random.sample(range(N), N)

def forward_with_levy(solution, alpha=1.0, lambda_=1.5):
    steps = levy_flight_custom(len(solution), lambda_)
    return [x + alpha * step for x, step in zip(solution, steps)]

def backward_to_permutation(real_vector, villes):
    min_val = min(real_vector)
    ranks = [None] * len(real_vector)

    for i, val in enumerate(real_vector):
        if val == min_val:
            ranks[i] = 0
            break

    indexed = [(i, val) for i, val in enumerate(real_vector) if val != min_val]
    sorted_desc = sorted(indexed, key=lambda x: x[1], reverse=True)

    for rank, (idx, _) in enumerate(sorted_desc, start=1):
        ranks[idx] = rank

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

    return [villes[r] for r in ranks]

def format_tour(tour):
    return " → ".join(tour + [tour[0]])

# === Fonction principale d’expérimentation ===
def run_experiment(N):
    print(f"\n--- Expérience avec N = {N} villes ---")

    villes = [f"Ville{i}" for i in range(N)]
    DIST = generate_distance_matrix(N)

    all_costs = []
    all_times = []
    all_convergences = []

    for run in range(num_runs):
        start = time.time()

        population = [[villes[i] for i in generate_initial_solution(N)] for _ in range(POP_SIZE)]
        fitness = [cost(sol, villes, DIST) for sol in population]
        best_tour = population[np.argmin(fitness)]
        best_cost = min(fitness)
        convergence = [best_cost]

        for gen in range(1, MAX_GEN + 1):
            i = random.randint(0, POP_SIZE - 1)
            xi = population[i]
            xi_indices = [villes.index(v) for v in xi]

            z = forward_with_levy(xi_indices, ALPHA, LAMBDA)
            x_new = backward_to_permutation(z, villes)
            f_new = cost(x_new, villes, DIST)

            j = random.randint(0, POP_SIZE - 1)

            if f_new < fitness[j]:
                population[j] = x_new
                fitness[j] = f_new

            abandon_count = int(PA * POP_SIZE)
            worst_indices = np.argsort(fitness)[-abandon_count:]

            for k in worst_indices:
                new_indices = generate_initial_solution(N)
                z = forward_with_levy(new_indices, ALPHA, LAMBDA)
                new_solution = backward_to_permutation(z, villes)
                new_c = cost(new_solution, villes, DIST)
                population[k] = new_solution
                fitness[k] = new_c

            current_best = min(fitness)
            if current_best < best_cost:
                best_cost = current_best
                best_tour = population[np.argmin(fitness)]

            convergence.append(best_cost)

        end = time.time()
        all_costs.append(best_cost)
        all_times.append(end - start)
        all_convergences.append(convergence)

        print(f"Run {run + 1}: Best cost = {best_cost}, Time = {end - start:.2f}s")

    print(f"\nRésumé pour N={N} sur {num_runs} exécutions :")
    print(f"  ➔ Meilleur coût : {min(all_costs)}")
    print(f"  ➔ Coût moyen    : {sum(all_costs) / num_runs:.2f}")
    print(f"  ➔ Écart-type    : {statistics.stdev(all_costs):.2f}")
    print(f"  ➔ Temps moyen   : {sum(all_times) / num_runs:.3f} s")

    moy_convergence = [sum(gen) / num_runs for gen in zip(*all_convergences)]
    plt.plot(moy_convergence, label=f"N={N}")

    return villes, best_tour, best_cost

if __name__ == "__main__":
    plt.figure(figsize=(10,6))
    for N_test in [8, 20, 30, 50]:
        villes, best_tour, best_cost = run_experiment(N_test)

    plt.xlabel("Générations")
    plt.ylabel("Coût")
    plt.title("Courbes moyennes de convergence du Cuckoo Search selon N")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
