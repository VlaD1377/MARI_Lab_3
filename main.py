import numpy as np
import time
from abc_algorithm import ABC
from functions import dixon_price
from optimal_solver import DixonPriceExact

dim = 10
runs = 100

results = []
solutions = []
abc_instances = []
times = []
seeds = []

for run in range(runs):
    seed = np.random.randint(0, 10000000)
    np.random.seed(seed)

    abc = ABC(
        dixon_price,
        dim,
        min=-10,
        max=10,
        sn=30,
        limit=50,
        iterations=300,
        c=0.0,
        phi_mode="def"   # "def", "lin", "exp", "adp"
    )

    start = time.time()
    x, f = abc.solve()
    end = time.time()

    results.append(f)
    solutions.append(x)
    abc_instances.append(abc)
    times.append(end - start)
    seeds.append(seed)

    print(f"Run {run + 1}: seed = {seed}, f = {f}, time = {end - start:.4f} s")

results = np.array(results)
times = np.array(times)

best_index = np.argmin(results)

best_f = results[best_index]
best_x = solutions[best_index]
best_abc = abc_instances[best_index]
best_time = times[best_index]
best_seed = seeds[best_index]

print("\n=== Statistical results ===")
print("Best seed:", best_seed)
print("Best f:", best_f)
print("Best x:", *best_x, sep=" ")
print(f"Mean f ± Std: {results.mean()} ± {results.std()}")
print(f"Best run time: {best_time:.4f} s")
print(f"Mean time: {times.mean():.4f} s")

print("\n=== Optimal Solver ===")
exact_solver = DixonPriceExact(dim)
x_opt, f_opt = exact_solver.solve()
print("Optimal f:", f_opt)
print("Optimal x:", *x_opt, sep=" ")

# print("\n=== Best run iterations ===")
# best_abc.print_iterations()
best_abc.plot_convergence()

best_abc.plot_surface_and_trajectory(dim_x=0, dim_y=1)