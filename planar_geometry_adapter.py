"""Drop-in geometry/PSO adapter for the existing optimization workflow.

Keep your current S11/gain scoring functions. Replace the old box-based geometry
imports/functions in optimization_controller.py with the functions from here.
"""

from __future__ import annotations

import numpy as np

import base_antenna_config as base_cfg
from planar_wgs import make_design_from_config
from planar_wgs_to_ansys import write_planar_wgs_script
from pso_optimizer import ParticleSwarmOptimizer


def make_base_particle():
    """Compatibility name: returns a planar double-sided design, not a 3-D box."""
    return make_design_from_config(base_cfg)



def get_design_bounds():
    design = make_base_particle()

    lower_bounds = np.zeros(
        design.variable_count,
        dtype=float,
    )

    upper_bounds = np.ones(
        design.variable_count,
        dtype=float,
    )

    return lower_bounds, upper_bounds


def vector_to_wgs_particle(
    vector,
):
    design = make_base_particle()

    design.apply_vector(
        vector,
        threshold=base_cfg.THRESHOLD,
    )

    return design


def export_design_vector_to_hfss(
    vector,
    filename="current_candidate.py",
    object_prefix=None,
):
    design = vector_to_wgs_particle(vector)
    report = design.validation_report(require_single_component=True)
    fractions = design.metal_fraction()

    print("Planar WGS validation:")
    print("  Top valid:", report["top"]["is_valid"], report["top"]["errors"])
    print("  Bottom valid:", report["bottom"]["is_valid"], report["bottom"]["errors"])
    print("  Metal fractions:", fractions)

    if object_prefix is not None:
        base_cfg.GENERATED_OBJECT_PREFIX = str(object_prefix)

    return write_planar_wgs_script(design, script_path=filename, config=base_cfg)


def create_optimizer(n_particles=8, seed=1):
    lower_bounds, upper_bounds = get_design_bounds()
    return ParticleSwarmOptimizer(
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        n_particles=n_particles,
        seed=seed,
    )
