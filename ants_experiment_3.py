import numpy as np
import matplotlib.pyplot as plt

# =============== НАЛАШТУВАННЯ ===============
cities_file_path = "/Users/mykolabi/Downloads/cities_100.npy"

NUM_ANTS = 50            # фіксована кількість мурах
GENERATIONS = 25         # фіксована кількість поколінь
RUNS_PER_CELL = 5        # скільки запусків для кожної пари (α,β)

alpha_values = [0.5, 1, 2, 4]
beta_values  = [0.5, 1, 2, 4]

p = 0.5       # коефіцієнт випаровування
Q = 1.0
pheromones_0 = 0.01

# =============== ЗАВАНТАЖЕННЯ КАРТИ ===============
cities = np.load(cities_file_path)
n = cities.shape[0]

distance = np.zeros((n, n))
reverse = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        dist = np.linalg.norm(cities[i] - cities[j])
        distance[i, j] = dist
        if i != j:
            reverse[i, j] = 1.0 / dist


# =============== ФУНКЦІЯ ACO ===============
def run_aco(alpha, beta):
    pher = np.ones((n, n)) * pheromones_0
    best_route = np.inf

    for gen in range(GENERATIONS):
        routes = np.zeros((NUM_ANTS, n), dtype=int)
        route_len = np.zeros(NUM_ANTS)

        starts = np.random.choice(n, NUM_ANTS)

        for k in range(NUM_ANTS):
            routes[k, 0] = starts[k]

            for s in range(1, n):
                x = routes[k, s - 1]

                tau = pher[x] ** alpha
                eta = reverse[x] ** beta

                prob = tau * eta
                prob[routes[k, :s]] = 0

                if prob.sum() == 0:
                    remaining = list(set(range(n)) - set(routes[k, :s]))
                    next_city = np.random.choice(remaining)
                else:
                    prob = prob / prob.sum()
                    next_city = np.searchsorted(np.cumsum(prob), np.random.rand())

                routes[k, s] = next_city

            full = np.append(routes[k], routes[k, 0])
            L = sum(distance[full[i], full[i + 1]] for i in range(n))
            route_len[k] = L

            if L < best_route:
                best_route = L

        # Оновлення феромонів
        pher *= (1 - p)
        for k in range(NUM_ANTS):
            full = np.append(routes[k], routes[k, 0])
            for i in range(n):
                pher[full[i], full[i + 1]] += Q / route_len[k]

    return best_route


# =============== ЕКСПЕРИМЕНТ: GRID SEARCH α × β ===============
heatmap = np.zeros((len(beta_values), len(alpha_values)))

print("Починаємо параметричний аналіз α–β...\n")

for i, beta in enumerate(beta_values):
    for j, alpha in enumerate(alpha_values):
        print(f"α={alpha}, β={beta}")

        best_over_runs = np.inf

        for r in range(RUNS_PER_CELL):
            value = run_aco(alpha, beta)
            best_over_runs = min(best_over_runs, value)

        heatmap[i, j] = best_over_runs


# =============== ВІЗУАЛІЗАЦІЯ: HEATMAP ===============
plt.figure(figsize=(8, 6))
plt.imshow(heatmap, cmap="viridis", origin="lower")

plt.xticks(range(len(alpha_values)), alpha_values)
plt.yticks(range(len(beta_values)), beta_values)

plt.xlabel("α (вплив феромону)")
plt.ylabel("β (евристика — 1/відстань)")
plt.title("Параметричний аналіз ACO: найкраща довжина маршруту")

cbar = plt.colorbar()
cbar.set_label("Найкраща знайдена довжина маршруту")

plt.show()

print("\nГотово! Параметричний аналіз завершено.")
