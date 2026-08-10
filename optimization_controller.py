"""
Connect the planar waffle geometry, HFSS CSV readers,
gain/S11 scoring, and binary particle swarm optimizer.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np

import base_antenna_config as base_cfg

from ansys_s11_bridge import (
    read_gain_csv,
    read_s11_csv,
)

from design_evaluator import score_design

from design_preparation import (
    prepare_design_for_hfss,
)

from planar_wgs import (
    make_design_from_config,
)

from planar_wgs_to_ansys import (
    write_planar_wgs_script,
)

from pso_optimizer import (
    ParticleSwarmOptimizer,
)


# =========================================================
# Convert a binary PSO vector into a planar design
# =========================================================

def vector_to_planar_design(
    vector: Sequence[int],
):
    """
    Convert a Binary PSO vector into a PlanarWGSDesign.

    Vector order:
        top variables first
        bottom variables second
    """

    vector_array = np.asarray(
        vector,
        dtype=np.int8,
    ).reshape(-1)

    if not np.all(
        np.isin(
            vector_array,
            [0, 1],
        )
    ):
        raise ValueError(
            "Binary PSO vectors must contain only 0 and 1."
        )

    design = make_design_from_config(
        base_cfg
    )

    if vector_array.size != design.variable_count:
        raise ValueError(
            f"Expected {design.variable_count} variables, "
            f"but received {vector_array.size}."
        )

    design.apply_vector(
        vector_array
    )

    return design


# =========================================================
# Create the Binary PSO
# =========================================================

def create_optimizer(
    n_particles: int = 8,
    seed: int = 1,
    max_generations: int = 10,
) -> ParticleSwarmOptimizer:
    """
    Create the Binary PSO using the current planar-grid size.
    """

    design = make_design_from_config(
        base_cfg
    )

    return ParticleSwarmOptimizer(
        n_dimensions=design.variable_count,
        n_particles=n_particles,
        inertia_start=base_cfg.PSO_INERTIA_START,
        inertia_end=base_cfg.PSO_INERTIA_END,
        cognitive=base_cfg.PSO_COGNITIVE,
        social=base_cfg.PSO_SOCIAL,
        velocity_limit=base_cfg.PSO_VELOCITY_LIMIT,
        max_generations=max_generations,
        seed=seed,
    )


# =========================================================
# Prepare and export one PSO vector
# =========================================================

def export_design_vector_to_hfss(
    vector: Sequence[int],
    filename: str = "current_candidate.py",
    object_prefix: str = "WGS_CURRENT",
    return_metadata: bool = False,
):
    """
    Convert the vector into a planar design, repair it,
    validate it, and write the exact repaired design to an
    HFSS automation script.

    When return_metadata=True, return:

        script_path, geometry_stats
    """

    raw_design = vector_to_planar_design(
        vector
    )

    prepared_design, geometry_stats = (
        prepare_design_for_hfss(
            raw_design,
            config=base_cfg,
        )
    )

    # write_planar_wgs_script reads the prefix from config.
    had_original_prefix = hasattr(
        base_cfg,
        "GENERATED_OBJECT_PREFIX",
    )

    original_prefix = getattr(
        base_cfg,
        "GENERATED_OBJECT_PREFIX",
        None,
    )

    base_cfg.GENERATED_OBJECT_PREFIX = (
        str(object_prefix)
    )

    try:
        script_path = write_planar_wgs_script(
            prepared_design,
            script_path=filename,
            config=base_cfg,
        )

    finally:
        # Restore the configuration after writing the script.
        if had_original_prefix:
            base_cfg.GENERATED_OBJECT_PREFIX = (
                original_prefix
            )
        else:
            delattr(
                base_cfg,
                "GENERATED_OBJECT_PREFIX",
            )

    if return_metadata:
        return (
            script_path,
            geometry_stats,
        )

    return script_path
# =========================================================
# Frequency-window helper
# =========================================================

def _filter_target_window(
    frequency_ghz,
    values,
    *,
    label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Keep only data inside the target-frequency window.

    For example:
        target = 2.4 GHz
        window = 0.1 GHz
        accepted range = 2.3 through 2.5 GHz
    """

    frequency_array = np.asarray(
        frequency_ghz,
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
            f"{label} frequency and value arrays have "
            f"different lengths: "
            f"{frequency_array.size} and "
            f"{value_array.size}."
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

    target_frequency = float(
        base_cfg.TARGET_FREQUENCY_GHZ
    )

    target_window = float(
        base_cfg.TARGET_WINDOW_GHZ
    )

    target_mask = (
        np.abs(
            frequency_array
            - target_frequency
        )
        <= target_window
    )

    if not np.any(target_mask):
        lower_frequency = (
            target_frequency
            - target_window
        )

        upper_frequency = (
            target_frequency
            + target_window
        )

        raise ValueError(
            f"{label} contains no valid data between "
            f"{lower_frequency} and "
            f"{upper_frequency} GHz."
        )

    return (
        frequency_array[target_mask],
        value_array[target_mask],
    )


# =========================================================
# Combine RF and geometry scores
# =========================================================

def finalize_optimizer_score(
    stats: Dict[str, Any],
    geometry_stats: Dict[str, Any],
):
    """
    Add target-frequency, transparency, and repair terms
    to the RF scores returned by design_evaluator.py.

    The optimizer minimizes, so better antennas receive
    more-negative optimizer scores.
    """

    required_rf_keys = (
        "s11_score",
        "gain_score",
        "delta_f_score",
        "best_s11_frequency_ghz",
        "best_gain_frequency_ghz",
    )

    missing_keys = [
        key
        for key in required_rf_keys
        if key not in stats
    ]

    if missing_keys:
        raise KeyError(
            "design_evaluator.score_design() did not "
            "return the required statistics: "
            + ", ".join(missing_keys)
        )

    target_frequency = float(
        base_cfg.TARGET_FREQUENCY_GHZ
    )

    target_window = max(
        float(
            base_cfg.TARGET_WINDOW_GHZ
        ),
        1.0e-12,
    )

    best_s11_frequency = float(
        stats[
            "best_s11_frequency_ghz"
        ]
    )

    best_gain_frequency = float(
        stats[
            "best_gain_frequency_ghz"
        ]
    )

    # Average distance of the best S11 and best gain
        # Score S11 and gain placement separately.
    # S11 is given more weight because antenna matching
    # should occur near the requested operating frequency.

    s11_target_error = abs(
        best_s11_frequency
        - target_frequency
    )

    gain_target_error = abs(
        best_gain_frequency
        - target_frequency
    )

    s11_target_score = (
        10.0
        * math.exp(
            -(
                s11_target_error
                / target_window
            ) ** 2
        )
    )

    gain_target_score = (
        10.0
        * math.exp(
            -(
                gain_target_error
                / target_window
            ) ** 2
        )
    )

    target_frequency_score = (
        0.70 * s11_target_score
        + 0.30 * gain_target_score
    )

    # Keep one combined error value for your printout.
    target_frequency_error = (
        0.70 * s11_target_error
        + 0.30 * gain_target_error
    )

    combined_metal_fraction = float(
        geometry_stats[
            "combined_metal_fraction"
        ]
    )

    combined_metal_fraction = float(
        np.clip(
            combined_metal_fraction,
            0.0,
            1.0,
        )
    )

    transparency_fraction = (
        1.0
        - combined_metal_fraction
    )

    transparency_score = (
        10.0
        * transparency_fraction
    )

    weight_sum = (
        base_cfg.S11_SCORE_WEIGHT
        + base_cfg.GAIN_SCORE_WEIGHT
        + base_cfg.ALIGNMENT_SCORE_WEIGHT
        + base_cfg.TARGET_FREQUENCY_SCORE_WEIGHT
        + base_cfg.TRANSPARENCY_SCORE_WEIGHT
    )

    if not math.isclose(
        weight_sum,
        1.0,
        rel_tol=1.0e-9,
        abs_tol=1.0e-9,
    ):
        raise ValueError(
            "Objective weights must add to 1.0. "
            f"The current total is {weight_sum}."
        )

    positive_score = (
        base_cfg.S11_SCORE_WEIGHT
        * float(stats["s11_score"])
        + base_cfg.GAIN_SCORE_WEIGHT
        * float(stats["gain_score"])
        + base_cfg.ALIGNMENT_SCORE_WEIGHT
        * float(stats["delta_f_score"])
        + base_cfg.TARGET_FREQUENCY_SCORE_WEIGHT
        * target_frequency_score
        
    )

    repair_fraction = float(
        geometry_stats[
            "repair_fraction"
        ]
    )

    repair_penalty = (
        float(
            base_cfg.REPAIR_PENALTY_SCALE
        )
        * repair_fraction
    )

    # PSO minimizes this value.
    optimizer_score = (
        -positive_score
        + repair_penalty
    )

    updated_stats = dict(stats)

    # Preserve the old RF-only score for debugging.
    updated_stats[
        "rf_band_score_before_geometry"
    ] = stats.get(
        "band_score"
    )

    updated_stats.update(
        {
            "target_frequency_ghz": (
                target_frequency
            ),
            "target_frequency_error_ghz": (
                target_frequency_error
            ),
            "s11_target_error_ghz": (
                s11_target_error
            ),
            "gain_target_error_ghz": (
                gain_target_error
            ),
            "s11_target_score": (
                s11_target_score
            ),
            "gain_target_score": (
                gain_target_score
            ),
            "target_frequency_score": (
                float(
                    target_frequency_score
                )
            ),
            "combined_metal_fraction": (
                combined_metal_fraction
            ),
            "transparency_fraction": (
                transparency_fraction
            ),
            "transparency_score": (
                transparency_score
            ),
            "repair_changed_count": int(
                geometry_stats[
                    "repair_changed_count"
                ]
            ),
            "repair_fraction": (
                repair_fraction
            ),
            "repair_penalty": (
                repair_penalty
            ),
            "geometry_hash": (
                geometry_stats[
                    "geometry_hash"
                ]
            ),
            "score_version": (
                base_cfg.SCORE_VERSION
            ),
            # This is now the new complete positive score.
            "band_score": (
                positive_score
            ),
        }
    )

    return (
        float(optimizer_score),
        updated_stats,
    )


# =========================================================
# Read and score HFSS results
# =========================================================

def score_hfss_csv(
    s11_csv_path: str,
    gain_csv_path: str,
    geometry_stats: Dict[str, Any],
):
    """
    Read one antenna's S11 and gain CSV files and calculate
    the final objective value supplied to Binary PSO.
    """

    if geometry_stats is None:
        raise ValueError(
            "geometry_stats is required so transparency "
            "and repair penalties can be calculated."
        )

    s11_result = read_s11_csv(
        s11_csv_path
    )

    gain_result = read_gain_csv(
        gain_csv_path
    )

    s11_frequency, s11_values = (
        _filter_target_window(
            s11_result.frequency,
            s11_result.s11,
            label="S11 CSV",
        )
    )

    gain_frequency, gain_values = (
        _filter_target_window(
            gain_result["frequency"],
            gain_result["gain"],
            label="Gain CSV",
        )
    )

    # The old optimizer score is ignored because the final
    # score below includes geometry and transparency.
    _, rf_stats = score_design(
        s11_frequency_ghz=s11_frequency,
        s11_db=s11_values,
        gain_frequency_ghz=gain_frequency,
        gain_db=gain_values,
    )

    return finalize_optimizer_score(
        rf_stats,
        geometry_stats,
    )