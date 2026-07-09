import copy
import numpy as np

from WGS_pixels import WGS_Antenna, mutate
from validator_updated_only import validate_wgs_particle, summarize_validation_report

ds = 0.5e-3
a = 20 * ds
b = 10 * ds
c = 100 * ds

particle = WGS_Antenna(
    size=np.array([a, b, c]),
    resolution=np.array([int(a / ds), int(b / ds), int(c / ds)]),
    pad_ring_t=np.array([0.5e-2, 0.5e-2]),
    randomized=True,
    alpha=0.5,
)

before_grid = copy.deepcopy(particle.conductor_grid)

mutated_particle = mutate(copy.deepcopy(particle), alpha=0.02)

after_grid = mutated_particle.conductor_grid

changed = 0
for i in range(len(before_grid)):
    for j in range(len(before_grid[i])):
        if before_grid[i][j] != after_grid[i][j]:
            changed += 1

report = validate_wgs_particle(mutated_particle)
summary = summarize_validation_report(report)

print("Changed cells:", changed)
print("Valid after mutation:", summary["is_valid"])
print("Errors:", summary["errors"])
print("Metal components:", summary["num_metal_components"])
print("Isolated cells:", summary["num_isolated_cells"])
print("Diagonal touches:", summary["num_diagonal_touches"])
