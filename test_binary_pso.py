import numpy as np

from pso_optimizer import (
    ParticleSwarmOptimizer,
)


optimizer = ParticleSwarmOptimizer(
    n_dimensions=100,
    n_particles=4,
    max_generations=3,
    seed=1,
)

first_generation = optimizer.ask()

assert first_generation.shape == (
    4,
    100,
)

assert np.all(
    np.isin(
        first_generation,
        [0, 1],
    )
)

optimizer.tell(
    [4.0, 2.0, 3.0, 1.0]
)

second_generation = optimizer.ask()

assert np.all(
    np.isin(
        second_generation,
        [0, 1],
    )
)

best_vector, best_score = (
    optimizer.best()
)

assert best_score == 1.0

print("Binary PSO test passed.")
print("Best score:", best_score)
print(
    "Changed cells:",
    np.count_nonzero(
        first_generation
        != second_generation
    ),
)