"""
example_ansys_s11_workflow.py

Example showing how to use the ANSYS S11 bridge with your current WGS files.

This example:
    1. Creates a WGS_Antenna particle using your existing class.
    2. Validates the particle using your existing validator.
    3. If valid, runs ANSYS/HFSS and reads frequency + S11.

Important:
    The bridge does not yet send the WGS geometry into HFSS. Your HFSS project
    must already contain the antenna geometry and the S11 report. This file only
    adds the ANSYS -> CSV -> Python S11 data path.
"""

from __future__ import annotations

import numpy as np

from WGS_pixels import WGS_Antenna
from validator_updated_only import validate_wgs_particle, summarize_validation_report
from ansys_s11_bridge import objective_from_s11, run_ansys_export, write_export_script


# Set this to True only after editing ansys_config.py.
RUN_ANSYS = False


def make_demo_particle() -> WGS_Antenna:
    ds = 0.5e-3
    a = 20 * ds
    b = 10 * ds
    c = 100 * ds

    return WGS_Antenna(
        size=np.array([a, b, c]),
        resolution=np.array([int(a / ds), int(b / ds), int(c / ds)]),
        pad_ring_t=np.array([0.5e-2, 0.5e-2]),
        randomized=True,
        alpha=0.5,
    )


def main() -> None:
    particle = make_demo_particle()

    report = validate_wgs_particle(particle)
    summary = summarize_validation_report(report)
    print("Particle valid:", summary["is_valid"])
    print("Validation errors:", summary["errors"])

    if not report["is_valid"]:
        print("Not running ANSYS because this particle is invalid.")
        return

    if not RUN_ANSYS:
        script_path = write_export_script()
        print("ANSYS run is disabled for safety.")
        print("Generated HFSS script:", script_path)
        print("Edit ansys_config.py, then set RUN_ANSYS = True in this example.")
        return

    result = run_ansys_export()
    objective = objective_from_s11(result)

    print("Frequency points:", len(result.frequency))
    print("Minimum S11:", result.min_s11_db)
    print("Frequency at minimum S11:", result.min_s11_frequency)
    print("Optimizer objective:", objective)


if __name__ == "__main__":
    main()
