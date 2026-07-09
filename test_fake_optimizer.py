import copy
import random
import numpy as np

from WGS_pixels import WGS_Antenna, mutate
from validator_updated_only import validate_wgs_particle, summarize_validation_report


def make_particle():
    ds = 0.5e-3
    a = 20 * ds
    b = 10 * ds
    c = 100 * ds

    return WGS_Antenna(
        size=np.array([a, b, c]),
        resolution=np.array([int(a / ds), int(b / ds), int(c / ds)]),
        pad_ring_t=np.array([0.5e-2, 0.5e-2]),

        # For testing, start simple instead of super random
        randomized=False,
        alpha=0.0,
    )


def fake_score_particle(particle):
    """
    Fake score for testing optimizer logic.
    Higher is better.

    Later, this gets replaced with real HFSS S11 score.
    """
    report = validate_wgs_particle(particle)
    summary = summarize_validation_report(report)

    isolated = summary["num_isolated_cells"]
    diagonal = summary["num_diagonal_touches"]
    disconnected = summary["num_disconnected_components"]

    metal_count = 0
    for row in particle.conductor_grid:
        for cell in row:
            if cell:
                metal_count += 1

    score = 0

    # Small reward for metal
    score += 0.01 * metal_count

    # Penalties for invalid geometry
    score -= 10 * isolated
    score -= 20 * diagonal
    score -= 50 * disconnected

    return score, summary


def main():
    population_size = 6
    generations = 5
    mutation_rate = 0.02

    population = [make_particle() for _ in range(population_size)]

    best_particle = None
    best_score = -float("inf")

    for gen in range(generations):
        scored_population = []

        for particle in population:
            score, summary = fake_score_particle(particle)
            scored_population.append((score, particle, summary))

            if score > best_score:
                best_score = score
                best_particle = copy.deepcopy(particle)

        scored_population.sort(key=lambda item: item[0], reverse=True)

        best_gen_score = scored_population[0][0]
        best_gen_summary = scored_population[0][2]

        print(f"\nGeneration {gen}")
        print("Best score this generation:", best_gen_score)
        print("Best score overall:", best_score)
        print("Best particle valid:", best_gen_summary["is_valid"])
        print("Isolated cells:", best_gen_summary["num_isolated_cells"])
        print("Diagonal touches:", best_gen_summary["num_diagonal_touches"])
        print("Disconnected components:", best_gen_summary["num_disconnected_components"])

        # Keep top 2 particles
        parents = [
            scored_population[0][1],
            scored_population[1][1],
        ]

        # Create next generation
        new_population = [
            copy.deepcopy(parents[0]),
            copy.deepcopy(parents[1]),
        ]

        while len(new_population) < population_size:
            parent = random.choice(parents)
            new_child = mutate(copy.deepcopy(parent), alpha=mutation_rate)
            new_population.append(new_child)

        population = new_population

    print("\nFinal best score:", best_score)


if __name__ == "__main__":
    main()