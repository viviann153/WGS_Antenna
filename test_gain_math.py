from design_evaluator import (
    s11_component_score,
    gain_component_score,
    frequency_alignment_score,
    score_design,
)


def almost_equal(actual, expected, tolerance=1e-6):
    assert abs(actual - expected) <= tolerance, (
        f"Expected {expected}, received {actual}"
    )


# ---------------------------------------------------------
# Test the individual equations
# ---------------------------------------------------------

# S11 = -10 dB should receive 0.
almost_equal(
    s11_component_score(-10.0),
    0.0,
)

# S11 = -20 dB should receive 8.75.
almost_equal(
    s11_component_score(-20.0),
    8.75,
)

# 0 dBi -> c = 1 -> gain score = 0.
almost_equal(
    gain_component_score(0.0),
    0.0,
)

# 3.0103 dBi -> c = 2 -> gain score = 8.75.
almost_equal(
    gain_component_score(3.01029995664),
    8.75,
)

# Perfect frequency alignment should receive 10.
almost_equal(
    frequency_alignment_score(0.0),
    10.0,
)

# With coefficient 1e-17, a 1 GHz difference receives 0.
almost_equal(
    frequency_alignment_score(1e9),
    0.0,
)


# ---------------------------------------------------------
# Test the complete score
# ---------------------------------------------------------

s11_frequency = [2.3, 2.4, 2.5]
s11_db = [-12.0, -20.0, -15.0]

gain_frequency = [2.3, 2.4, 2.5]
gain_db = [0.0, 2.0, 3.01029995664]

optimizer_score, stats = score_design(
    s11_frequency,
    s11_db,
    gain_frequency,
    gain_db,
)

# Best S11 occurs at 2.4 GHz.
almost_equal(
    stats["best_s11_frequency_ghz"],
    2.4,
)

# Best gain occurs at 2.5 GHz.
almost_equal(
    stats["best_gain_frequency_ghz"],
    2.5,
)

# Difference is 0.1 GHz.
almost_equal(
    stats["delta_f_ghz"],
    0.1,
)

# Expected:
# S11 score      = 8.75
# Gain score     = 8.75
# Delta-f score  = 9.9
#
# Band score:
# 0.4(8.75) + 0.4(8.75) + 0.2(9.9) = 8.98
almost_equal(
    stats["band_score"],
    8.98,
)

# PSO minimizes, so objective is negative.
almost_equal(
    optimizer_score,
    -8.98,
)

print("All gain and scoring tests passed.")

same_s11_frequency = [2.3, 2.4, 2.5]
same_s11 = [-12.0, -20.0, -15.0]

low_gain = [0.0, 0.5, 1.0]
high_gain = [0.0, 2.0, 4.0]

low_gain_objective, _ = score_design(
    same_s11_frequency,
    same_s11,
    same_s11_frequency,
    low_gain,
)

high_gain_objective, _ = score_design(
    same_s11_frequency,
    same_s11,
    same_s11_frequency,
    high_gain,
)

assert high_gain_objective < low_gain_objective

print("Higher gain correctly produces a better PSO objective.")

gain_aligned = [0.0, 3.01029995664, 1.0]
gain_not_aligned = [0.0, 1.0, 3.01029995664]

aligned_objective, aligned_stats = score_design(
    s11_frequency,
    s11_db,
    gain_frequency,
    gain_aligned,
)

not_aligned_objective, not_aligned_stats = score_design(
    s11_frequency,
    s11_db,
    gain_frequency,
    gain_not_aligned,
)

assert aligned_stats["delta_f_hz"] == 0.0
assert aligned_objective < not_aligned_objective

print("Frequency alignment correctly improves the score.")