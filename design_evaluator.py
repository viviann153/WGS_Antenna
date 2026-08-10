"""
Calculate smooth S11, gain, and frequency-alignment scores
for one HFSS antenna simulation.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

import base_antenna_config as base_cfg


def _prepare_arrays(
    frequencies: Sequence[float],
    values: Sequence[float],
    *,
    label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert frequency/value data to finite one-dimensional
    NumPy arrays.
    """

    frequency_array = np.asarray(
        frequencies,
        dtype=float,
    ).reshape(-1)

    value_array = np.asarray(
        values,
        dtype=float,
    ).reshape(-1)

    if (
        frequency_array.size
        != value_array.size
    ):
        raise ValueError(
            f"{label} frequency and value arrays must "
            f"have the same length. Received "
            f"{frequency_array.size} frequencies and "
            f"{value_array.size} values."
        )

    finite_mask = (
        np.isfinite(frequency_array)
        & np.isfinite(value_array)
    )

    frequency_array = (
        frequency_array[finite_mask]
    )

    value_array = (
        value_array[finite_mask]
    )

    if frequency_array.size == 0:
        raise ValueError(
            f"{label} contains no finite data."
        )

    return (
        frequency_array,
        value_array,
    )


def _linear_score(
    value: float,
    bad_value: float,
    good_value: float,
) -> float:
    """
    Return a score from 0 through 10.

    The score is zero at bad_value and ten at good_value.
    """

    if math.isclose(
        bad_value,
        good_value,
    ):
        raise ValueError(
            "The good and bad score limits cannot be equal."
        )

    normalized = (
        value - bad_value
    ) / (
        good_value - bad_value
    )

    return float(
        10.0
        * np.clip(
            normalized,
            0.0,
            1.0,
        )
    )


def score_design(
    *,
    s11_frequency_ghz,
    s11_db,
    gain_frequency_ghz,
    gain_db,
):
    """
    Score the RF behavior of one design.

    Returned component scores are all between 0 and 10.
    The returned optimizer score is negative because the
    optimizer minimizes.
    """

    (
        s11_frequency,
        s11_values,
    ) = _prepare_arrays(
        s11_frequency_ghz,
        s11_db,
        label="S11",
    )

    (
        gain_frequency,
        gain_values,
    ) = _prepare_arrays(
        gain_frequency_ghz,
        gain_db,
        label="Gain",
    )

    # More-negative S11 is better.
    best_s11_index = int(
        np.argmin(s11_values)
    )

    best_s11_db = float(
        s11_values[best_s11_index]
    )

    best_s11_frequency_ghz = float(
        s11_frequency[
            best_s11_index
        ]
    )

    # Larger gain is better.
    best_gain_index = int(
        np.argmax(gain_values)
    )

    best_gain_db = float(
        gain_values[best_gain_index]
    )

    best_gain_frequency_ghz = float(
        gain_frequency[
            best_gain_index
        ]
    )

        # -----------------------------------------------------
    # S11 score
    # -----------------------------------------------------

    s11_bad = float(
        base_cfg.S11_BAD_DB
    )

    s11_good = float(
        base_cfg.S11_GOOD_DB
    )

    if math.isclose(
        s11_bad,
        s11_good,
    ):
        raise ValueError(
            "S11_BAD_DB and S11_GOOD_DB cannot be equal."
        )

    s11_score = float(
        10.0
        * np.clip(
            (
                s11_bad
                - best_s11_db
            )
            / (
                s11_bad
                - s11_good
            ),
            0.0,
            1.0,
        )
    )

    # -----------------------------------------------------
    # Gain score
    # -----------------------------------------------------

    gain_score = _linear_score(
        value=best_gain_db,
        bad_value=float(
            base_cfg.GAIN_BAD_DB
        ),
        good_value=float(
            base_cfg.GAIN_GOOD_DB
        ),
    )

    # -----------------------------------------------------
    # S11/gain frequency alignment
    # -----------------------------------------------------

    delta_f_ghz = abs(
        best_s11_frequency_ghz
        - best_gain_frequency_ghz
    )

    alignment_tolerance = max(
        float(
            base_cfg.ALIGNMENT_TOLERANCE_GHZ
        ),
        1.0e-12,
    )

    delta_f_score = (
        10.0
        * math.exp(
            -(
                delta_f_ghz
                / alignment_tolerance
            ) ** 2
        )
    )

    # This RF-only result is retained for diagnostics.
    # optimization_controller.py adds target frequency,
    # transparency, and repair penalties afterward.
    rf_band_score = (
        0.40 * s11_score
        + 0.40 * gain_score
        + 0.20 * delta_f_score
    )

    optimizer_score = (
        -rf_band_score
    )

    stats = {
        "best_s11_db": (
            best_s11_db
        ),
        "best_s11_frequency_ghz": (
            best_s11_frequency_ghz
        ),
        "best_gain_db": (
            best_gain_db
        ),
        "best_gain_frequency_ghz": (
            best_gain_frequency_ghz
        ),
        "delta_f_ghz": (
            delta_f_ghz
        ),
        "s11_score": (
            float(s11_score)
        ),
        "gain_score": (
            float(gain_score)
        ),
        "delta_f_score": (
            float(delta_f_score)
        ),
        "band_score": (
            float(rf_band_score)
        ),
    }

    return (
        float(optimizer_score),
        stats,
    )