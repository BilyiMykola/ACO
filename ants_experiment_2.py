import numpy as np
import matplotlib.pyplot as plt


# =========== НАЛАШТУВАННЯ ===========
cities_file_path = "/Users/mykolabi/Downloads/cities_100.npy"
ANTS = 100                        # Фіксована кількість мурах
MAX_GENERATIONS = 50            # Максимальна кількість поколінь
RUNS_PER_GEN = 5                 # Скільки запусків на одну кількість поколінь

# Параметри ACO
a = 1
b = 3
p = 0.5
Q = 1
pheromones_0 = 0.01


# =========== ЗАВАНТАЖЕННЯ КАРТИ ===========
cities = np.load(cities_file_path)
n = cities.shape[0]

# Обчислення матриць
distance = np.zeros((n, n))
reverse = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        dist = np.linalg.norm(cities[i] - cities[j])
        distance[i, j] = dist
        if i != j:
            reverse[i, j] = 1.0 / dist


# =========== ACO ДЛЯ КОНКРЕТНОЇ КІЛЬКОСТІ ПОКОЛІНЬ ===========
def run_aco_for_generations(generations, ants):
    pher = np.ones((n, n)) * pheromones_0
    best_route_len = np.inf

    for gen in range(generations):
        routes = np.zeros((ants, n), dtype=int)
        route_len = np.zeros(ants)

        start_positions = np.random.choice(n, ants)

        for k in range(ants):
            routes[k, 0] = start_positions[k]

            for s in range(1, n):
                x = routes[k, s - 1]
                prob = (pher[x] ** a) * (reverse[x] ** b)

                # заборона відвіданих міст
                prob[routes[k, :s]] = 0

                if prob.sum() == 0:
                    remaining = list(set(range(n)) - set(routes[k, :s]))
                    next_city = np.random.choice(remaining)
                else:
                    prob = prob / prob.sum()
                    next_city = np.searchsorted(np.cumsum(prob), np.random.rand())

                routes[k, s] = next_city

            # довжина маршруту + повернення в старт
            full = np.append(routes[k], routes[k, 0])
            S = sum(distance[full[i], full[i + 1]] for i in range(n))
            route_len[k] = S

            if S < best_route_len:
                best_route_len = S

        # оновлення феромонів
        pher *= (1 - p)
        for k in range(ants):
            full = np.append(routes[k], routes[k, 0])
            for i in range(n):
                pher[full[i], full[i + 1]] += Q / route_len[k]

    return best_route_len


# =========== ЕКСПЕРИМЕНТ =============
gen_values = []
best_values = []

print("Починаємо експеримент з поколіннями...")

for gens in range(1, MAX_GENERATIONS + 1):
    print(f"Покоління = {gens}")

    best = np.inf
    for r in range(RUNS_PER_GEN):
        result = run_aco_for_generations(gens, ANTS)
        if result < best:
            best = result

    gen_values.append(gens)
    best_values.append(best)


# =========== ГРАФІК ===========
plt.figure(figsize=(10, 6))
plt.plot(gen_values, best_values, marker="o")
plt.xlabel("Кількість поколінь")
plt.ylabel("Найкраща довжина маршруту")
plt.title("Вплив кількості поколінь на якість розв’язку ACO")
plt.grid(True)
plt.show()

print("\nЕксперимент завершено!")
