import copy
import random
import numpy as np

from WGS_pixels import WGS_Antenna, mutate
from validator_updated_only import validate_wgs_particle, summarize_validation_report
from ansys_s11_bridge import read_s11_csv, objective_from_s11


CSV_PATH = r"C:\Users\vivix\OneDrive\Documents\Stuff\s11_export.csv"


def make_particle():
    ds = 0.5e-3
    a = 20 * ds
    b = 10 * ds
    c = 100 * ds

    return WGS_Antenna(
        size=np.array([a, b, c]),
        resolution=np.array([int(a / ds), int(b / ds), int(c / ds)]),
        pad_ring_t=np.array([0.5e-2, 0.5e-2]),
        randomized=False,
        alpha=0.0,
    )


def score_particle_with_s11(particle):
    """
    Uses real S11 data from the HFSS CSV.
    Also includes geometry penalties so invalid particles score worse.
    """
    # 1. Read real HFSS S11 CSV
    result = read_s11_csv(CSV_PATH)

    # 2. Convert S11 to optimizer score
    s11_score = objective_from_s11(result)

    # 3. Validate particle geometry
    report = validate_wgs_particle(particle)
    summary = summarize_validation_report(report)

    isolated = summary["num_isolated_cells"]
    diagonal = summary["num_diagonal_touches"]
    disconnected = summary["num_disconnected_components"]

    # 4. Penalize invalid geometry
    penalty = 0
    penalty += 10 * isolated
    penalty += 20 * diagonal
    penalty += 50 * disconnected

    final_score = s11_score - penalty

    return final_score, summary, result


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
            score, summary, s11_result = score_particle_with_s11(particle)
            scored_population.append((score, particle, summary, s11_result))

            if score > best_score:
                best_score = score
                best_particle = copy.deepcopy(particle)

        scored_population.sort(key=lambda item: item[0], reverse=True)

        best_score_gen = scored_population[0][0]
        best_summary = scored_population[0][2]
        best_s11_result = scored_population[0][3]

        print(f"\nGeneration {gen}")
        print("Best score this generation:", best_score_gen)
        print("Best score overall:", best_score)
        print("Best particle valid:", best_summary["is_valid"])
        print("Isolated cells:", best_summary["num_isolated_cells"])
        print("Diagonal touches:", best_summary["num_diagonal_touches"])
        print("Disconnected components:", best_summary["num_disconnected_components"])

        print("HFSS minimum S11:", best_s11_result.min_s11_db)
        print("HFSS frequency at min S11:", best_s11_result.min_s11_frequency)

        # Keep top 2
        parents = [
            scored_population[0][1],
            scored_population[1][1],
        ]

        # Make next generation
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