import tkinter as tk
from tkinter import messagebox, filedialog
import numpy as np
import matplotlib.pyplot as plt
import os

cities_file_path = None

def load_cities():
    global cities_file_path
    file_path = filedialog.askopenfilename(
        title="Виберіть файл міст",
        filetypes=[("NumPy files", "*.npy")]
    )
    if file_path:
        cities_file_path = file_path
        cities = np.load(cities_file_path)
        n = cities.shape[0]
        entry_n.delete(0, tk.END)
        entry_n.insert(0, str(n))
        check_one_per_city_availability()
        messagebox.showinfo("Інформація", f"Файл міст завантажено: {os.path.basename(file_path)}\nКількість міст: {n}")

def save_cities(cities):
    file_path = filedialog.asksaveasfilename(title="Зберегти карту міст", defaultextension=".npy",
                                             filetypes=[("NumPy files", "*.npy")])
    if file_path:
        np.save(file_path, cities)
        messagebox.showinfo("Інформація", f"Карта міст збережена у файл: {os.path.basename(file_path)}")

def toggle_start_city():
    # Якщо поле стартового міста не пусте — обидва чекбокси блокуються
    if entry_start_city.get().strip():
        chk_random.config(state='disabled')
        chk_one_per_city.config(state='disabled')
    else:
        chk_random.config(state='normal')
        check_one_per_city_availability()

def check_one_per_city_availability():
    # "По одній мурахі на місто" доступна лише якщо кількість мурах = кількість міст
    try:
        ants = int(entry_ants.get())
        n = int(entry_n.get())
        if ants == n:
            chk_one_per_city.config(state='normal')
        else:
            chk_one_per_city.config(state='disabled')
            var_one_per_city.set(False)
    except ValueError:
        chk_one_per_city.config(state='disabled')
        var_one_per_city.set(False)

def on_checkbox_change():
    # Логіка взаємного виключення: можна вибрати тільки один чекбокс
    if var_random.get():
        var_one_per_city.set(False)
    elif var_one_per_city.get():
        var_random.set(False)

def run_aco():
    global cities_file_path
    try:
        ages = int(entry_ages.get())
        ants = int(entry_ants.get())
        n = int(entry_n.get())
        a = float(entry_a.get())
        b = float(entry_b.get())
        p = float(entry_p.get())
        Q = float(entry_Q.get())
        pheromones_0 = float(entry_pher.get())
        start_city = entry_start_city.get().strip()
        start_city = int(start_city)-1 if start_city else None
        random_position = var_random.get()
        one_per_city = var_one_per_city.get()
    except ValueError:
        messagebox.showerror("Помилка", "Всі параметри мають бути числами!")
        return

    # -----------------------------
    # Ініціалізація координат міст
    # -----------------------------
    if cities_file_path and os.path.exists(cities_file_path):
        cities = np.load(cities_file_path)
        n = cities.shape[0]
    else:
        cities = np.random.rand(n, 2) * 100

    distance = np.zeros((n, n))
    reverse = np.zeros((n, n))
    pher_on_routes = np.ones((n, n)) * pheromones_0

    for i in range(n):
        for j in range(n):
            dist = np.linalg.norm(cities[i] - cities[j])
            distance[i, j] = dist
            if i != j:
                reverse[i, j] = 1.0 / dist

    best_distance = np.inf
    best_route = None

    for ii in range(ages):
        routes_1 = np.zeros((ants, n), dtype=int)
        distances_1 = np.zeros(ants)

        # Визначаємо стартові міста мурах
        if start_city is not None:
            routes_1[:, 0] = start_city
        elif one_per_city:
            routes_1[:, 0] = np.random.permutation(n)
        elif random_position:
            routes_1[:, 0] = np.random.randint(0, n, size=ants)
        else:
            city_mix = np.random.permutation(n)
            for k in range(ants):
                routes_1[k, 0] = city_mix[k % n]

        for k in range(ants):
            for s in range(1, n):
                city_id = routes_1[k, s - 1]
                priority = (pher_on_routes[city_id, :] ** a) * (reverse[city_id, :] ** b)
                priority[routes_1[k, :s]] = 0
                if priority.sum() == 0:
                    remaining = list(set(range(n)) - set(routes_1[k, :s]))
                    next_city = np.random.choice(remaining)
                else:
                    priority = priority / priority.sum()
                    cumsum = np.cumsum(priority)
                    r = np.random.rand()
                    next_city = np.where(cumsum >= r)[0][0]
                routes_1[k, s] = next_city

            opt_routes = np.append(routes_1[k, :], routes_1[k, 0])
            S = sum(distance[opt_routes[i], opt_routes[i + 1]] for i in range(n))
            distances_1[k] = S

            if S < best_distance:
                best_distance = S
                best_route = routes_1[k, :].copy()
                cities_final = cities[best_route, :]
                cities_cycle = np.vstack([cities_final, cities_final[0]])
                plt.clf()
                plt.plot(cities_cycle[:, 0], cities_cycle[:, 1], 'k-o')
                for idx, (x, y) in enumerate(cities_final):
                    plt.text(x+0.5, y+0.5, str(best_route[idx]+1), fontsize=9, color='red')
                plt.title(f'Покоління {ii+1}, Мураха {k+1}, Довжина найкращого маршруту {best_distance:.2f}')
                plt.pause(0.1)

        pher_on_routes *= (1 - p)
        for u in range(ants):
            opt_routes = np.append(routes_1[u, :], routes_1[u, 0])
            for t in range(n):
                x = opt_routes[t]
                y = opt_routes[t + 1]
                pher_on_routes[x, y] += Q / distances_1[u]

    plt.show()
    # messagebox.showinfo("Результат", f"Найкраща дистанція: {best_distance:.2f}")

# -----------------------------
# GUI
# -----------------------------
root = tk.Tk()
root.title("Параметри алгоритму мурашиної колонії")

labels = ["Кількість поколінь", "Кількість мурах", "Кількість міст",
          "Важливість феромону", "Важливість відстані", "Коефіцієнт випаровування феромону",
          "Кількість феромону, що залишає мураха", "Початкова кількість феромону", "Стартове місто (опційно)"]

entry_ages = tk.Entry(root); entry_ages.insert(0, "50")
entry_ants = tk.Entry(root); entry_ants.insert(0, "60")
entry_n = tk.Entry(root); entry_n.insert(0, "60")
entry_a = tk.Entry(root); entry_a.insert(0, "1")
entry_b = tk.Entry(root); entry_b.insert(0, "3")
entry_p = tk.Entry(root); entry_p.insert(0, "0.5")
entry_Q = tk.Entry(root); entry_Q.insert(0, "1")
entry_pher = tk.Entry(root); entry_pher.insert(0, "0.01")
entry_start_city = tk.Entry(root); entry_start_city.insert(0, "")

entries = [entry_ages, entry_ants, entry_n, entry_a, entry_b, entry_p, entry_Q, entry_pher, entry_start_city]

for i, entry in enumerate(entries):
    tk.Label(root, text=labels[i]).grid(row=i, column=0, sticky="w")
    entry.grid(row=i, column=1)
    if entry in [entry_ants, entry_n]:
        entry.bind("<KeyRelease>", lambda e: check_one_per_city_availability())

# Опції мурах
var_random = tk.BooleanVar(value=True)
var_one_per_city = tk.BooleanVar(value=False)
chk_random = tk.Checkbutton(root, text="Випадкове положення мурах у містах", variable=var_random,
                            command=on_checkbox_change)
chk_one_per_city = tk.Checkbutton(root, text="По одній мурахі на місто", variable=var_one_per_city,
                                  command=on_checkbox_change)

chk_random.grid(row=len(entries), column=0, columnspan=2, sticky="w")
chk_one_per_city.grid(row=len(entries)+1, column=0, columnspan=2, sticky="w")

entry_start_city.bind("<KeyRelease>", lambda e: toggle_start_city())

# Кнопки
tk.Button(root, text="Старт", command=run_aco).grid(row=len(entries)+2, column=0, columnspan=2, pady=5)
tk.Button(root, text="Завантажити карту міст", command=load_cities).grid(row=len(entries)+3, column=0, columnspan=2, pady=5)
tk.Button(root, text="Зберегти карту міст", command=lambda: save_cities(
    cities if 'cities' in globals() else np.random.rand(int(entry_n.get()), 2) * 100)).grid(row=len(entries)+4, column=0, columnspan=2, pady=5)

root.mainloop()
