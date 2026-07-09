"""
Example: export a WGS_Antenna particle into HFSS geometry.

This example only generates the HFSS IronPython script by default. After you edit
ansys_config.py, set RUN_ANSYS = True to launch ANSYS and create the geometry.
"""

from __future__ import annotations

import numpy as np

from WGS_pixels import WGS_Antenna
from validator_updated_only import validate_wgs_particle, summarize_validation_report
from wgs_to_ansys_geometry import export_wgs_particle_to_ansys, write_wgs_geometry_script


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
    print("Errors:", summary["errors"])

    if not report["is_valid"]:
        print("Not exporting because the particle is invalid.")
        print("Repair it first, or set validate_geometry=False for debugging only.")
        return

    if not RUN_ANSYS:
        script_path = write_wgs_geometry_script(
            particle,
            object_prefix="WGS",
            unit="mm",
            material="copper",
            validate_geometry=True,
            close_ansys=False,
        )
        print("ANSYS run disabled. Generated geometry script:", script_path)
        return

    script_path = export_wgs_particle_to_ansys(
        particle,
        object_prefix="WGS",
        unit="mm",
        material="copper",
        validate_geometry=True,
        close_ansys=False,
        run=True,
    )
    print("Exported WGS geometry with script:", script_path)


if __name__ == "__main__":
    main()
