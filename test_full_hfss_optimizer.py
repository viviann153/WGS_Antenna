import copy
import random
import numpy as np

from WGS_pixels import WGS_Antenna, mutate
from validator_updated_only import validate_wgs_particle, summarize_validation_report
from ansys_s11_bridge import run_ansys_export
from wgs_to_ansys_geometry import export_wgs_particle_to_ansys

def objective_with_frequency_penalty(
    result,
    target_freq=2.4,
    search_window=0.5,
    freq_penalty_weight=10,
):
    """
    Higher score is better.

    This scores S11 near the target frequency instead of using
    the deepest S11 dip anywhere in the whole sweep.

    NOTE:
    If your HFSS CSV frequency is in GHz, use target_freq=2.4.
    If your HFSS CSV frequency is in Hz, use target_freq=2.4e9.
    """

    freq = result.frequency
    s11 = result.s11

    mask = (freq >= target_freq - search_window) & (freq <= target_freq + search_window)

    if not np.any(mask):
        raise ValueError("No frequency points found near the target frequency.")

    local_freq = freq[mask]
    local_s11 = s11[mask]

    best_index = np.argmin(local_s11)

    best_s11 = local_s11[best_index]
    best_freq = local_freq[best_index]

    s11_score = -best_s11
    distance_penalty = freq_penalty_weight * abs(best_freq - target_freq)

    final_score = s11_score - distance_penalty

    return final_score, best_s11, best_freq

def score_particle_with_hfss(particle):
    """
    Full path:
    particle -> export geometry to HFSS -> run/export S11 -> read CSV -> score
    """

    # 1. Validate particle before sending to HFSS
    report = validate_wgs_particle(particle)
    summary = summarize_validation_report(report)

    if not summary["is_valid"]:
        return -1e9, summary, None, None, None

    # 2. Export this particle geometry into HFSS
    export_wgs_particle_to_ansys(
        particle,
        object_prefix="WGS",
        unit="mm",
        material="copper",
        validate_geometry=True,
        close_ansys=False,
        run=True,
    )

    # 3. Run HFSS/export S11/read CSV
    result = run_ansys_export()

    # 4. Score near target frequency
    score, best_s11, best_freq = objective_with_frequency_penalty(
        result,
        target_freq=2.4,
        search_window=0.5,
        freq_penalty_weight=10,
    )

    return score, summary, result, best_s11, best_freq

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

def main():
    # Start very small because HFSS is slow
    population_size = 2
    generations = 1
    mutation_rate = 0.02

    population = [make_particle() for _ in range(population_size)]

    best_particle = None
    best_score = -float("inf")

    for gen in range(generations):
        scored_population = []

        print(f"\nGeneration {gen}")

        for index, particle in enumerate(population):
            print(f"\nRunning HFSS for particle {index}...")

            score, summary, result, best_s11, best_freq = score_particle_with_hfss(particle)

            scored_population.append((score, particle, summary, result))

            print("Score:", score)
            print("Valid:", summary["is_valid"])

            if result is not None:
                print("Best S11 near target:", best_s11)
                print("Frequency of best S11 near target:", best_freq)
                print("Overall min S11:", result.min_s11_db)
                print("Overall min S11 frequency:", result.min_s11_frequency)

            if score > best_score:
                best_score = score
                best_particle = copy.deepcopy(particle)

        scored_population.sort(key=lambda item: item[0], reverse=True)

        print("\nBest score this generation:", scored_population[0][0])
        print("Best score overall:", best_score)

        # Keep top particles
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