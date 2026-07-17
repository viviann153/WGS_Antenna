import numpy as np


TARGET_FREQ_GHZ = 2.4

# Temporary development window around 2.4 GHz.
# Replace this with the actual limits of the band you are evaluating.
SEARCH_HALF_WIDTH_GHZ = 0.5

# With frequency in Hz:
# 1e-17 gives a delta-f score of 0 at a 1 GHz difference.
DELTA_F_COEFFICIENT = 1e-17

MIN_COMPONENT_SCORE = -10.0
MAX_COMPONENT_SCORE = 10.0


def _validate_arrays(frequency, values, value_name):
    frequency = np.asarray(frequency, dtype=float)
    values = np.asarray(values, dtype=float)

    if frequency.ndim != 1 or values.ndim != 1:
        raise ValueError(f"{value_name} frequency and values must be 1-D arrays.")

    if len(frequency) != len(values):
        raise ValueError(
            f"{value_name} frequency and value arrays have different lengths."
        )

    if len(frequency) == 0:
        raise ValueError(f"{value_name} arrays cannot be empty.")

    if not np.all(np.isfinite(frequency)):
        raise ValueError(f"{value_name} frequency contains invalid numbers.")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{value_name} data contains invalid numbers.")

    return frequency, values


def _select_frequency_window(
    frequency_ghz,
    values,
    target_freq_ghz,
    half_width_ghz,
    value_name,
):
    frequency_ghz, values = _validate_arrays(
        frequency_ghz,
        values,
        value_name,
    )

    mask = (
        (frequency_ghz >= target_freq_ghz - half_width_ghz)
        & (frequency_ghz <= target_freq_ghz + half_width_ghz)
    )

    if not np.any(mask):
        raise ValueError(
            f"No {value_name} data exists between "
            f"{target_freq_ghz - half_width_ghz} and "
            f"{target_freq_ghz + half_width_ghz} GHz."
        )

    return frequency_ghz[mask], values[mask]


def s11_component_score(best_s11_db):
    """
    Score_S11 = 10 - 10^4 / x^3
    where x = abs(best S11 in dB).
    """
    x = abs(float(best_s11_db))

    if x < 1e-12:
        return MIN_COMPONENT_SCORE

    raw_score = 10.0 - (10.0**4) / (x**3)

    return float(
        np.clip(
            raw_score,
            MIN_COMPONENT_SCORE,
            MAX_COMPONENT_SCORE,
        )
    )


def gain_component_score(best_gain_db):
    """
    c = 10^(gain_dB / 10)
    Score_gain = 10 * [1 - (1/c)^3]
    """
    c = 10.0 ** (float(best_gain_db) / 10.0)

    # Prevent division by zero for extremely negative gain values.
    c = max(c, 1e-12)

    raw_score = 10.0 * (1.0 - (1.0 / c) ** 3)

    return float(
        np.clip(
            raw_score,
            MIN_COMPONENT_SCORE,
            MAX_COMPONENT_SCORE,
        )
    )


def frequency_alignment_score(
    delta_f_hz,
    coefficient=DELTA_F_COEFFICIENT,
):
    """
    Score_delta_f = 10 - coefficient * delta_f^2
    """
    raw_score = 10.0 - coefficient * float(delta_f_hz) ** 2

    return float(
        np.clip(
            raw_score,
            MIN_COMPONENT_SCORE,
            MAX_COMPONENT_SCORE,
        )
    )


def score_design(
    s11_frequency_ghz,
    s11_db,
    gain_frequency_ghz,
    gain_db,
    target_freq_ghz=TARGET_FREQ_GHZ,
    search_half_width_ghz=SEARCH_HALF_WIDTH_GHZ,
):
    """
    Calculate one band score from S11, gain, and frequency alignment.

    PSO minimizes, so this function returns the negative band score.
    """

    s11_frequency_ghz, s11_db = _select_frequency_window(
        s11_frequency_ghz,
        s11_db,
        target_freq_ghz,
        search_half_width_ghz,
        "S11",
    )

    gain_frequency_ghz, gain_db = _select_frequency_window(
        gain_frequency_ghz,
        gain_db,
        target_freq_ghz,
        search_half_width_ghz,
        "gain",
    )

    best_s11_index = int(np.argmin(s11_db))
    best_gain_index = int(np.argmax(gain_db))

    best_s11_db = float(s11_db[best_s11_index])
    best_s11_frequency_ghz = float(
        s11_frequency_ghz[best_s11_index]
    )

    best_gain_db = float(gain_db[best_gain_index])
    best_gain_frequency_ghz = float(
        gain_frequency_ghz[best_gain_index]
    )

    delta_f_ghz = abs(
        best_s11_frequency_ghz - best_gain_frequency_ghz
    )
    delta_f_hz = delta_f_ghz * 1e9

    s11_score = s11_component_score(best_s11_db)
    gain_score = gain_component_score(best_gain_db)
    delta_f_score = frequency_alignment_score(delta_f_hz)

    band_score = (
        0.4 * s11_score
        + 0.4 * gain_score
        + 0.2 * delta_f_score
    )

    # ParticleSwarmOptimizer treats smaller values as better.
    optimizer_score = -band_score

    stats = {
        "best_s11_db": best_s11_db,
        "best_s11_frequency_ghz": best_s11_frequency_ghz,
        "best_gain_db": best_gain_db,
        "best_gain_frequency_ghz": best_gain_frequency_ghz,
        "delta_f_ghz": delta_f_ghz,
        "delta_f_hz": delta_f_hz,
        "s11_score": s11_score,
        "gain_score": gain_score,
        "delta_f_score": delta_f_score,
        "band_score": float(band_score),
        "optimizer_score": float(optimizer_score),
    }

    return float(optimizer_score), stats