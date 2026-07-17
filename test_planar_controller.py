"""
Test the connection between the planar waffle design,
the PSO design vector, and the generated HFSS script.

This test does not launch HFSS.

Run:
    python test_planar_controller.py
"""

from pathlib import Path

import numpy as np

import base_antenna_config as cfg

from planar_geometry_adapter import (
    get_design_bounds,
    vector_to_wgs_particle,
    export_design_vector_to_hfss,
)


# Always create the test script beside this file.
CURRENT_FOLDER = Path(__file__).resolve().parent

OUTPUT_SCRIPT = CURRENT_FOLDER / "solid_patch_test.py"

EXPECTED_ROWS = 23
EXPECTED_COLUMNS = 19
EXPECTED_VARIABLE_COUNT = 357
EXPECTED_TEMPLATE_NAME = "TopPatchTemplate"


def check(condition, message):
    """
    Stop the test and display a useful message when a
    requirement is not satisfied.
    """

    if not condition:
        raise AssertionError(message)


def print_generated_delete_lines(script_text):
    """
    Print lines from the generated HFSS script that involve
    deletion or the original patch object.
    """

    print("\nRelevant generated-script lines:")

    found_line = False

    for line_number, line in enumerate(
        script_text.splitlines(),
        start=1,
    ):
        if (
            "Delete" in line
            or EXPECTED_TEMPLATE_NAME in line
            or "template" in line.lower()
        ):
            print(
                f"  Line {line_number}: {line.strip()}"
            )
            found_line = True

    if not found_line:
        print("  No deletion-related lines were found.")


def main():
    print("=" * 70)
    print("Planar controller and HFSS export test")
    print("=" * 70)

    # -----------------------------------------------------
    # Test 1: Show which configuration file Python loaded
    # -----------------------------------------------------

    print("\nTest 1: Configuration file")

    print("  Configuration loaded from:")
    print(" ", Path(cfg.__file__).resolve())

    print(
        "  DELETE_TEMPLATE_CONDUCTORS:",
        cfg.DELETE_TEMPLATE_CONDUCTORS,
    )

    print(
        "  TOP_TEMPLATE_CONDUCTOR_OBJECTS:",
        cfg.TOP_TEMPLATE_CONDUCTOR_OBJECTS,
    )

    print(
        "  EXPORT_TOP_GRID:",
        getattr(cfg, "EXPORT_TOP_GRID", True),
    )

    print(
        "  EXPORT_BOTTOM_GRID:",
        getattr(cfg, "EXPORT_BOTTOM_GRID", True),
    )

    check(
        cfg.DELETE_TEMPLATE_CONDUCTORS is True,
        "DELETE_TEMPLATE_CONDUCTORS must be True for Step 14.",
    )

    check(
        EXPECTED_TEMPLATE_NAME
        in cfg.TOP_TEMPLATE_CONDUCTOR_OBJECTS,
        (
            "TOP_TEMPLATE_CONDUCTOR_OBJECTS must contain "
            "'TopPatchTemplate'."
        ),
    )

    check(
        getattr(cfg, "EXPORT_TOP_GRID", True) is True,
        "EXPORT_TOP_GRID must be True.",
    )

    check(
        getattr(cfg, "EXPORT_BOTTOM_GRID", True) is False,
        "EXPORT_BOTTOM_GRID must be False for the first test.",
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 2: Check physical dimensions
    # -----------------------------------------------------

    print("\nTest 2: Configured patch dimensions")

    patch_length_mm = (
        cfg.SUBSTRATE_LENGTH_M * 1000.0
    )

    patch_width_mm = (
        cfg.SUBSTRATE_WIDTH_M * 1000.0
    )

    cell_size_mm = (
        cfg.CELL_SIZE_M * 1000.0
    )

    print(
        "  Patch length:",
        patch_length_mm,
        "mm",
    )

    print(
        "  Patch width:",
        patch_width_mm,
        "mm",
    )

    print(
        "  Cell size:",
        cell_size_mm,
        "mm",
    )

    expected_rows = int(
        round(
            cfg.SUBSTRATE_WIDTH_M
            / cfg.CELL_SIZE_M
        )
    )

    expected_columns = int(
        round(
            cfg.SUBSTRATE_LENGTH_M
            / cfg.CELL_SIZE_M
        )
    )

    print(
        "  Calculated grid:",
        expected_rows,
        "rows x",
        expected_columns,
        "columns",
    )

    check(
        expected_rows == EXPECTED_ROWS,
        (
            f"Expected {EXPECTED_ROWS} rows, "
            f"received {expected_rows}."
        ),
    )

    check(
        expected_columns == EXPECTED_COLUMNS,
        (
            f"Expected {EXPECTED_COLUMNS} columns, "
            f"received {expected_columns}."
        ),
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 3: Check the PSO variable count
    # -----------------------------------------------------

    print("\nTest 3: PSO design bounds")

    lower_bounds, upper_bounds = (
        get_design_bounds()
    )

    variable_count = len(lower_bounds)

    print(
        "  Lower-bound count:",
        len(lower_bounds),
    )

    print(
        "  Upper-bound count:",
        len(upper_bounds),
    )

    print(
        "  PSO variable count:",
        variable_count,
    )

    check(
        len(lower_bounds) == len(upper_bounds),
        "Lower and upper bound counts do not match.",
    )

    check(
        variable_count == EXPECTED_VARIABLE_COUNT,
        (
            f"Expected {EXPECTED_VARIABLE_COUNT} variables, "
            f"received {variable_count}."
        ),
    )

    check(
        np.allclose(lower_bounds, 0.0),
        "Every lower bound should be zero.",
    )

    check(
        np.allclose(upper_bounds, 1.0),
        "Every upper bound should be one.",
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 4: Create a completely solid patch
    # -----------------------------------------------------

    print("\nTest 4: Solid patch vector")

    # Every adjustable value is above the 0.5 threshold.
    solid_vector = np.ones(
        variable_count,
        dtype=float,
    )

    design = vector_to_wgs_particle(
        solid_vector
    )

    print(
        "  Generated grid shape:",
        design.shape,
    )

    print(
        "  Number of top metal cells:",
        int(np.count_nonzero(design.top_grid)),
    )

    print(
        "  Total top cells:",
        int(design.top_grid.size),
    )

    top_metal_fraction = float(
        np.mean(design.top_grid)
    )

    print(
        "  Top metal fraction:",
        top_metal_fraction,
    )

    check(
        design.shape
        == (
            EXPECTED_ROWS,
            EXPECTED_COLUMNS,
        ),
        (
            "The generated design does not have the "
            "expected 23 x 19 shape."
        ),
    )

    check(
        np.all(design.top_grid),
        (
            "The solid test vector did not create a "
            "completely metal top patch."
        ),
    )

    check(
        abs(top_metal_fraction - 1.0) < 1e-12,
        "The top metal fraction should be exactly 1.0.",
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 5: Generate the standalone HFSS script
    # -----------------------------------------------------

    print("\nTest 5: Generate solid_patch_test.py")

    # Remove the previous copy to make sure the test does
    # not accidentally inspect an old generated file.
    if OUTPUT_SCRIPT.exists():
        OUTPUT_SCRIPT.unlink()
        print("  Removed old solid_patch_test.py")

    returned_path = export_design_vector_to_hfss(
        solid_vector,
        filename=str(OUTPUT_SCRIPT),
        object_prefix="WGS_SOLID_TEST",
    )

    # Some exporter versions return the path, while others
    # only write the file. Support either behavior.
    if returned_path is not None:
        generated_path = Path(
            returned_path
        ).resolve()
    else:
        generated_path = OUTPUT_SCRIPT.resolve()

    print("  Generated file:")
    print(" ", generated_path)

    check(
        generated_path.exists(),
        (
            "The exporter did not create "
            "solid_patch_test.py."
        ),
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 6: Inspect the generated deletion instructions
    # -----------------------------------------------------

    print(
        "\nTest 6: Check TopPatchTemplate deletion"
    )

    script_text = generated_path.read_text(
        encoding="utf-8"
    )

    print_generated_delete_lines(
        script_text
    )

    check(
        EXPECTED_TEMPLATE_NAME in script_text,
        (
            "The generated HFSS script does not contain "
            "'TopPatchTemplate'. The exporter is not "
            "receiving the configured template name."
        ),
    )

    check(
        "Delete" in script_text,
        (
            "The generated HFSS script does not contain "
            "a Delete command. Confirm that "
            "DELETE_TEMPLATE_CONDUCTORS is True."
        ),
    )

    check(
        "WGS_SOLID_TEST" in script_text,
        (
            "The generated script does not contain the "
            "requested WGS_SOLID_TEST prefix."
        ),
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Final result
    # -----------------------------------------------------

    print()
    print("=" * 70)
    print("All planar controller tests passed.")
    print("=" * 70)

    print("\nNext steps:")
    print("1. Open the generated solid_patch_test.py.")
    print(
        "2. Confirm the printed deletion lines include "
        "TopPatchTemplate."
    )
    print(
        "3. Run this exact generated file inside HFSS."
    )
    print(
        "4. Confirm TopPatchTemplate disappears and "
        "WGS_SOLID_TEST_TOP objects appear."
    )


if __name__ == "__main__":
    main()