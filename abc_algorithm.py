import numpy as np
import matplotlib.pyplot as plt

class ABC:
    def __init__(self, func, d, min, max, sn, limit, iterations, c=0, phi_mode="def"):
        # Історія
        self.best_history = []
        self.best_positions = []

        # Параметри
        self.func = func
        self.d = d
        self.min = min
        self.max = max
        self.sn = sn
        self.limit = limit
        self.iterations = iterations

        # Підтягування до глобально найкращого
        self.c = c

        # Динамічна зміна амплітуди кроку
        self.phi_mode = phi_mode
        self.c_exp = 0.01
        self.no_improve_counter = 0

    # Рахуємо "a" для динамічної амплітуди
    def compute_a(self, t):
        T = self.iterations
        if self.phi_mode == "lin":
            return 1 - t / T
        elif self.phi_mode == "exp":
            return np.exp(-self.c_exp * t)
        elif self.phi_mode == "adp":
            if self.no_improve_counter > 50:
                return 1.5
            else:
                return 1 - t / T
        elif self.phi_mode == "def":
            return 1.0

    # Відскакування координат
    def reflect_bounds(self, v):
        v_reflect = v.copy()
        for j in range(self.d):
            if v_reflect[j] < self.min:
                v_reflect[j] = self.min + (self.min - v_reflect[j])
            elif v_reflect[j] > self.max:
                v_reflect[j] = self.max - (v_reflect[j] - self.max)
        return v_reflect

    # Основна функція
    def solve(self):
        # Ініціалізація джерел їжі
        food_sources = np.random.uniform(self.min, self.max, (self.sn, self.d))
        fitness = np.array([self.func(x) for x in food_sources])
        trials = np.zeros(self.sn)

        best_idx = np.argmin(fitness)
        best_solution = food_sources[best_idx].copy()
        best_fitness = fitness[best_idx]

        for t in range(self.iterations):
            a_t = self.compute_a(t)

            # Робітниці
            for i in range(self.sn):
                k = np.random.choice([x for x in range(self.sn) if x != i])
                phi = np.random.uniform(-a_t, a_t, self.d)
                r = np.random.rand(self.d)

                v = food_sources[i] + phi * (food_sources[i] - food_sources[k]) - self.c * r * (food_sources[i] - best_solution)

                v = self.reflect_bounds(v)
                f_v = self.func(v)

                if f_v < fitness[i]:
                    food_sources[i] = v
                    fitness[i] = f_v
                    trials[i] = 0
                else:
                    trials[i] += 1

            # Спостерігачі
            prob = (1 / (1 + fitness)) / np.sum(1 / (1 + fitness))
            for _ in range(self.sn):
                i = np.random.choice(range(self.sn), p=prob)
                k = np.random.choice([x for x in range(self.sn) if x != i])
                phi = np.random.uniform(-a_t, a_t, self.d)
                r = np.random.rand(self.d)

                v = food_sources[i] + phi * (food_sources[i] - food_sources[k]) - self.c * r * (food_sources[i] - best_solution)

                v = self.reflect_bounds(v)
                f_v = self.func(v)

                if f_v < fitness[i]:
                    food_sources[i] = v
                    fitness[i] = f_v
                    trials[i] = 0
                else:
                    trials[i] += 1

            # Розвідники
            for i in range(self.sn):
                if trials[i] > self.limit:
                    food_sources[i] = np.random.uniform(self.min, self.max, self.d)
                    fitness[i] = self.func(food_sources[i])
                    trials[i] = 0

            # Оновлення глобального найкращого
            current_best = np.min(fitness)
            if current_best < best_fitness:
                best_fitness = current_best
                best_solution = food_sources[np.argmin(fitness)].copy()
                self.no_improve_counter = 0
            else:
                self.no_improve_counter += 1

            self.best_history.append(best_fitness)
            self.best_positions.append(best_solution.copy())

        return best_solution, best_fitness

    # Вивід у ітерацій консоль
    def print_iterations(self):
        if not self.best_history:
            print("History is empty. Run solve() first.")
            return

        total = len(self.best_history)
        for i, val in enumerate(self.best_history):
            print(f"Iteration {i + 1}/{total}, minimum f(x) = {val}")

    # Графік оптимізації f
    def plot_convergence(self):
        plt.figure()
        plt.plot(self.best_history)
        plt.yscale("log")
        plt.xlabel("Iteration")
        plt.ylabel("Minimum f(x) (log scale)")
        plt.title("ABC convergence (log scale)")
        plt.grid(True, which="both", linestyle="--")
        plt.show()

    def plot_surface_and_trajectory(self, dim_x=0, dim_y=1, grid_size=200):
        x_vals = np.linspace(self.min, self.max, grid_size)
        y_vals = np.linspace(self.min, self.max, grid_size)
        X, Y = np.meshgrid(x_vals, y_vals)

        Z = np.zeros_like(X)

        for i in range(grid_size):
            for j in range(grid_size):
                x = np.zeros(self.d)
                x[dim_x] = X[i, j]
                x[dim_y] = Y[i, j]
                Z[i, j] = self.func(x)

        trajectory = np.array(self.best_positions)
        traj_x = trajectory[:, dim_x]
        traj_y = trajectory[:, dim_y]

        # 2D
        plt.figure(figsize=(8, 6))
        plt.contourf(X, Y, Z, levels=50, cmap="viridis")
        plt.colorbar(label="f(x)")
        plt.plot(traj_x, traj_y, "r.-", label="Best trajectory")
        plt.scatter(traj_x[0], traj_y[0], c="red", s=100, label="Start")
        plt.scatter(traj_x[-1], traj_y[-1], c="white", s=100, label="End")
        plt.xlabel(f"x{dim_x+1}")
        plt.ylabel(f"x{dim_y+1}")
        plt.title("Dixon–Price (2D slice) + Best trajectory")
        plt.legend()
        plt.grid(True)
        plt.show()

        # 3D
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.85)
        ax.plot(traj_x, traj_y, self.best_history, "r.-", linewidth=3)

        ax.set_xlabel(f"x{dim_x+1}")
        ax.set_ylabel(f"x{dim_y+1}")
        ax.set_zlabel("f(x)")
        ax.set_title("Dixon–Price surface + Best trajectory")
        plt.show()
