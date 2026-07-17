"""
Connect the planar waffle geometry, HFSS CSV readers,
gain/S11 scoring, and particle swarm optimizer.
"""

from ansys_s11_bridge import (
    read_s11_csv,
    read_gain_csv,
)

from design_evaluator import score_design

from planar_geometry_adapter import (
    make_base_particle,
    get_design_bounds,
    vector_to_wgs_particle,
    export_design_vector_to_hfss,
    create_optimizer,
)


def score_hfss_csv(
    s11_csv_path,
    gain_csv_path,
):
    """
    Read one antenna's S11 and gain CSV files and calculate
    the objective value given to PSO.
    """

    s11_result = read_s11_csv(
        s11_csv_path
    )

    gain_result = read_gain_csv(
        gain_csv_path
    )

    optimizer_score, stats = score_design(
        s11_frequency_ghz=s11_result.frequency,
        s11_db=s11_result.s11,
        gain_frequency_ghz=gain_result["frequency"],
        gain_db=gain_result["gain"],
    )

    return optimizer_score, stats