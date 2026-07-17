"""
Test the planar waffle geometry using the real values from
base_antenna_config.py.

This test does not launch HFSS.

Run with:
    python test_planar_wgs_geometry.py
"""

import numpy as np

import base_antenna_config as cfg

from planar_wgs import make_design_from_config
from planar_wgs_to_ansys import (
    grid_to_rectangles,
    local_to_global,
    rectangle_points,
)


def almost_equal(
    actual,
    expected,
    tolerance=1e-12,
):
    difference = abs(float(actual) - float(expected))

    assert difference <= tolerance, (
        f"Expected {expected}, "
        f"received {actual}, "
        f"difference {difference}"
    )


def expected_grid_size():
    """
    Calculate the number of rows and columns expected from
    the configured physical dimensions and cell size.
    """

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

    return expected_rows, expected_columns


def expected_variable_count(
    rows,
    columns,
    border,
):
    """
    Calculate how many cells remain variable after removing
    a fixed metal border.
    """

    usable_rows = max(
        rows - 2 * border,
        0,
    )

    usable_columns = max(
        columns - 2 * border,
        0,
    )

    return usable_rows * usable_columns


def reconstruct_grid(shape, rectangles):
    """
    Rebuild a Boolean grid from the generated rectangles.
    """

    reconstructed = np.zeros(
        shape,
        dtype=bool,
    )

    for row_start, row_stop, col_start, col_stop in rectangles:
        reconstructed[
            row_start:row_stop,
            col_start:col_stop,
        ] = True

    return reconstructed


def main():
    print("=" * 65)
    print("Testing configured planar antenna geometry")
    print("=" * 65)

    design = make_design_from_config(cfg)

    expected_rows, expected_columns = (
        expected_grid_size()
    )

    # -----------------------------------------------------
    # Test 1: Grid dimensions
    # -----------------------------------------------------

    print("\nTest 1: Grid dimensions")

    print(
        "  Waffle length:",
        cfg.SUBSTRATE_LENGTH_M * 1000,
        "mm",
    )

    print(
        "  Waffle width:",
        cfg.SUBSTRATE_WIDTH_M * 1000,
        "mm",
    )

    print(
        "  Cell size:",
        cfg.CELL_SIZE_M * 1000,
        "mm",
    )

    print(
        "  Expected shape:",
        expected_rows,
        "rows x",
        expected_columns,
        "columns",
    )

    print(
        "  Actual shape:",
        design.shape[0],
        "rows x",
        design.shape[1],
        "columns",
    )

    assert design.shape == (
        expected_rows,
        expected_columns,
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 2: Variable-count calculation
    # -----------------------------------------------------

    print("\nTest 2: PSO variable count")

    expected_top_variables = 0
    expected_bottom_variables = 0

    if cfg.OPTIMIZE_TOP:
        expected_top_variables = (
            expected_variable_count(
                expected_rows,
                expected_columns,
                cfg.TOP_FIXED_BORDER_CELLS,
            )
        )

    if cfg.OPTIMIZE_BOTTOM:
        expected_bottom_variables = (
            expected_variable_count(
                expected_rows,
                expected_columns,
                cfg.BOTTOM_FIXED_BORDER_CELLS,
            )
        )

    expected_total_variables = (
        expected_top_variables
        + expected_bottom_variables
    )

    print(
        "  Expected top variables:",
        expected_top_variables,
    )

    print(
        "  Expected bottom variables:",
        expected_bottom_variables,
    )

    print(
        "  Expected total variables:",
        expected_total_variables,
    )

    print(
        "  Actual total variables:",
        design.variable_count,
    )

    assert (
        design.variable_count
        == expected_total_variables
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 3: Zero vector preserves fixed metal
    # -----------------------------------------------------

    print("\nTest 3: Fixed metal preservation")

    zero_vector = np.zeros(
        design.variable_count
    )

    design.apply_vector(
        zero_vector,
        threshold=cfg.THRESHOLD,
    )

    top_border = int(
        cfg.TOP_FIXED_BORDER_CELLS
    )

    if cfg.OPTIMIZE_TOP and top_border > 0:
        assert np.all(
            design.top_grid[
                :top_border,
                :,
            ]
        )

        assert np.all(
            design.top_grid[
                -top_border:,
                :,
            ]
        )

        assert np.all(
            design.top_grid[
                :,
                :top_border,
            ]
        )

        assert np.all(
            design.top_grid[
                :,
                -top_border:,
            ]
        )

        interior = design.top_grid[
            top_border:-top_border,
            top_border:-top_border,
        ]

        assert not np.any(interior)

    print("  Fixed border remains metal.")
    print("  Variable interior becomes empty.")
    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 4: Rectangle decomposition
    # -----------------------------------------------------

    print("\nTest 4: Rectangle decomposition")

    top_rectangles = grid_to_rectangles(
        design.top_grid
    )

    reconstructed_top = reconstruct_grid(
        design.shape,
        top_rectangles,
    )

    assert np.array_equal(
        reconstructed_top,
        design.top_grid,
    )

    print(
        "  Top metal rectangles:",
        len(top_rectangles),
    )

    print(
        "  Reconstructed grid matches original."
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 5: Configured center
    # -----------------------------------------------------

    print("\nTest 5: Coordinate-system center")

    calculated_center = local_to_global(
        (0.0, 0.0, 0.0),
        cfg,
    )

    print(
        "  Configured center:",
        cfg.SUBSTRATE_CENTER_M,
    )

    print(
        "  Calculated center:",
        calculated_center,
    )

    assert np.allclose(
        calculated_center,
        cfg.SUBSTRATE_CENTER_M,
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 6: Top and bottom Z positions
    # -----------------------------------------------------

    print("\nTest 6: Surface positions")

    first_cell = (
        0,
        1,
        0,
        1,
    )

    top_points = rectangle_points(
        design,
        first_cell,
        "top",
        cfg,
    )

    bottom_points = rectangle_points(
        design,
        first_cell,
        "bottom",
        cfg,
    )

    top_z = np.mean(
        [point[2] for point in top_points]
    )

    bottom_z = np.mean(
        [point[2] for point in bottom_points]
    )

    expected_top_z = (
        cfg.SUBSTRATE_CENTER_M[2]
        + cfg.SUBSTRATE_THICKNESS_M / 2
        + cfg.SURFACE_OFFSET_M
    )

    expected_bottom_z = (
        cfg.SUBSTRATE_CENTER_M[2]
        - cfg.SUBSTRATE_THICKNESS_M / 2
        - cfg.SURFACE_OFFSET_M
    )

    print(
        "  Expected top Z:",
        expected_top_z * 1000,
        "mm",
    )

    print(
        "  Actual top Z:",
        top_z * 1000,
        "mm",
    )

    print(
        "  Expected bottom Z:",
        expected_bottom_z * 1000,
        "mm",
    )

    print(
        "  Actual bottom Z:",
        bottom_z * 1000,
        "mm",
    )

    almost_equal(
        top_z,
        expected_top_z,
    )

    almost_equal(
        bottom_z,
        expected_bottom_z,
    )

    almost_equal(
        top_z - bottom_z,
        (
            cfg.SUBSTRATE_THICKNESS_M
            + 2 * cfg.SURFACE_OFFSET_M
        ),
    )

    print("  Result: PASS")

    # -----------------------------------------------------
    # Test 7: Patch boundary coordinates
    # -----------------------------------------------------

    print("\nTest 7: Waffle-region boundaries")

    all_top_points = []

    for rectangle in top_rectangles:
        all_top_points.extend(
            rectangle_points(
                design,
                rectangle,
                "top",
                cfg,
            )
        )

    minimum_x = min(
        point[0]
        for point in all_top_points
    )

    maximum_x = max(
        point[0]
        for point in all_top_points
    )

    minimum_y = min(
        point[1]
        for point in all_top_points
    )

    maximum_y = max(
        point[1]
        for point in all_top_points
    )

    expected_minimum_x = (
        cfg.SUBSTRATE_CENTER_M[0]
        - cfg.SUBSTRATE_LENGTH_M / 2
    )

    expected_maximum_x = (
        cfg.SUBSTRATE_CENTER_M[0]
        + cfg.SUBSTRATE_LENGTH_M / 2
    )

    expected_minimum_y = (
        cfg.SUBSTRATE_CENTER_M[1]
        - cfg.SUBSTRATE_WIDTH_M / 2
    )

    expected_maximum_y = (
        cfg.SUBSTRATE_CENTER_M[1]
        + cfg.SUBSTRATE_WIDTH_M / 2
    )

    almost_equal(
        minimum_x,
        expected_minimum_x,
    )

    almost_equal(
        maximum_x,
        expected_maximum_x,
    )

    almost_equal(
        minimum_y,
        expected_minimum_y,
    )

    almost_equal(
        maximum_y,
        expected_maximum_y,
    )

    print(
        "  X range:",
        minimum_x * 1000,
        "to",
        maximum_x * 1000,
        "mm",
    )

    print(
        "  Y range:",
        minimum_y * 1000,
        "to",
        maximum_y * 1000,
        "mm",
    )

    print("  Result: PASS")

    print()
    print("=" * 65)
    print("All configured antenna geometry tests passed.")
    print("=" * 65)


if __name__ == "__main__":
    main()