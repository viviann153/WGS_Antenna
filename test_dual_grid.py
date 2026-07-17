"""
Tests the dual-surface planar WGS design.

This test does not open HFSS.

Run:
    python test_dual_grid.py
"""

import numpy as np

import base_antenna_config as cfg

from planar_wgs import make_design_from_config

from planar_wgs_to_ansys import (
    grid_to_rectangles,
    rectangle_points,
)


def assert_close(
    actual,
    expected,
    tolerance=1e-12,
):
    difference = abs(
        float(actual) - float(expected)
    )

    assert difference <= tolerance, (
        f"Expected {expected}, "
        f"received {actual}. "
        f"Difference: {difference}"
    )


def reconstruct_grid(
    shape,
    rectangles,
):
    """
    Reconstruct a Boolean grid from the rectangles produced
    by grid_to_rectangles().
    """

    reconstructed = np.zeros(
        shape,
        dtype=bool,
    )

    for (
        row_start,
        row_stop,
        column_start,
        column_stop,
    ) in rectangles:
        reconstructed[
            row_start:row_stop,
            column_start:column_stop,
        ] = True

    return reconstructed


def test_shapes_and_counts():
    print()
    print("=" * 65)
    print("Test 1: Dual-grid shapes and variable counts")
    print("=" * 65)

    design = make_design_from_config(
        cfg
    )

    print(
        "Top shape:",
        design.top_shape,
    )

    print(
        "Bottom shape:",
        design.bottom_shape,
    )

    print(
        "Top variables:",
        design.top_variable_count,
    )

    print(
        "Bottom variables:",
        design.bottom_variable_count,
    )

    print(
        "Total variables:",
        design.variable_count,
    )

    assert design.top_shape == (
        23,
        19,
    ), (
        "Expected the top grid to be "
        "23 rows x 19 columns."
    )

    assert design.bottom_shape == (
        30,
        35,
    ), (
        "Expected the bottom grid to be "
        "30 rows x 35 columns."
    )

    assert (
        design.top_variable_count
        == 357
    ), (
        "Expected 357 top variables."
    )

    assert (
        design.bottom_variable_count
        == 916
    ), (
        "Expected 916 bottom variables. "
        "Check BOTTOM_FIXED_METAL_RECTS "
        "if this value is different."
    )

    assert (
        design.variable_count
        == 1273
    ), (
        "Expected 1273 combined variables."
    )

    print("Result: PASS")


def test_top_and_bottom_vector_split():
    print()
    print("=" * 65)
    print("Test 2: PSO vector splitting")
    print("=" * 65)

    design = make_design_from_config(
        cfg
    )

    top_count = (
        design.top_variable_count
    )

    bottom_count = (
        design.bottom_variable_count
    )

    # -----------------------------------------------------
    # First test:
    # top variables = metal
    # bottom variables = empty
    # -----------------------------------------------------

    vector = np.zeros(
        design.variable_count,
        dtype=float,
    )

    vector[
        :top_count
    ] = 1.0

    vector[
        top_count:
    ] = 0.0

    design.apply_vector(
        vector,
        threshold=0.5,
    )

    assert np.all(
        design.top_grid[
            design.top_variable_mask
        ]
    ), (
        "Top variables should all be metal."
    )

    assert not np.any(
        design.bottom_grid[
            design.bottom_variable_mask
        ]
    ), (
        "Bottom variables should all be empty."
    )

    # Fixed metal must remain metal.
    assert np.all(
        design.top_grid[
            design.top_fixed_metal
        ]
    )

    assert np.all(
        design.bottom_grid[
            design.bottom_fixed_metal
        ]
    )

    print(
        "Top-metal / bottom-empty split: PASS"
    )

    # -----------------------------------------------------
    # Second test:
    # top variables = empty
    # bottom variables = metal
    # -----------------------------------------------------

    vector[
        :top_count
    ] = 0.0

    vector[
        top_count:
    ] = 1.0

    design.apply_vector(
        vector,
        threshold=0.5,
    )

    assert not np.any(
        design.top_grid[
            design.top_variable_mask
        ]
    ), (
        "Top variables should all be empty."
    )

    assert np.all(
        design.bottom_grid[
            design.bottom_variable_mask
        ]
    ), (
        "Bottom variables should all be metal."
    )

    assert np.all(
        design.top_grid[
            design.top_fixed_metal
        ]
    )

    assert np.all(
        design.bottom_grid[
            design.bottom_fixed_metal
        ]
    )

    print(
        "Top-empty / bottom-metal split: PASS"
    )

    print(
        "Top vector length:",
        top_count,
    )

    print(
        "Bottom vector length:",
        bottom_count,
    )

    print("Result: PASS")


def test_copy_is_independent():
    print()
    print("=" * 65)
    print("Test 3: Independent design copy")
    print("=" * 65)

    original = make_design_from_config(
        cfg
    )

    copied = original.copy()

    copied.top_grid[:, :] = False
    copied.bottom_grid[:, :] = False

    # Changing the copy should not alter the original.
    assert not np.array_equal(
        original.top_grid,
        copied.top_grid,
    )

    assert not np.array_equal(
        original.bottom_grid,
        copied.bottom_grid,
    )

    print(
        "Changing the copy does not change "
        "the original."
    )

    print("Result: PASS")


def test_rectangle_decomposition():
    print()
    print("=" * 65)
    print("Test 4: Rectangle decomposition")
    print("=" * 65)

    design = make_design_from_config(
        cfg
    )

    # Create a repeatable mixed pattern.
    vector = np.zeros(
        design.variable_count,
        dtype=float,
    )

    vector[::3] = 1.0

    design.apply_vector(
        vector,
        threshold=0.5,
    )

    top_rectangles = grid_to_rectangles(
        design.top_grid
    )

    bottom_rectangles = grid_to_rectangles(
        design.bottom_grid
    )

    reconstructed_top = reconstruct_grid(
        design.top_shape,
        top_rectangles,
    )

    reconstructed_bottom = reconstruct_grid(
        design.bottom_shape,
        bottom_rectangles,
    )

    assert np.array_equal(
        reconstructed_top,
        design.top_grid,
    ), (
        "Top rectangle decomposition changed "
        "the top grid."
    )

    assert np.array_equal(
        reconstructed_bottom,
        design.bottom_grid,
    ), (
        "Bottom rectangle decomposition changed "
        "the bottom grid."
    )

    print(
        "Top rectangle count:",
        len(top_rectangles),
    )

    print(
        "Bottom rectangle count:",
        len(bottom_rectangles),
    )

    print("Result: PASS")


def test_surface_coordinates():
    print()
    print("=" * 65)
    print("Test 5: HFSS surface coordinates")
    print("=" * 65)

    design = make_design_from_config(
        cfg
    )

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

    print("Top first-cell points:")

    for point in top_points:
        print(
            tuple(
                value * 1000
                for value in point
            ),
            "mm",
        )

    print("Bottom first-cell points:")

    for point in bottom_points:
        print(
            tuple(
                value * 1000
                for value in point
            ),
            "mm",
        )

    top_x_values = [
        point[0]
        for point in top_points
    ]

    top_y_values = [
        point[1]
        for point in top_points
    ]

    top_z_values = [
        point[2]
        for point in top_points
    ]

    bottom_x_values = [
        point[0]
        for point in bottom_points
    ]

    bottom_y_values = [
        point[1]
        for point in bottom_points
    ]

    bottom_z_values = [
        point[2]
        for point in bottom_points
    ]

    # Top first cell:
    # X = -19 mm to -17 mm
    # Y = 21 mm to 23 mm
    # Z = 1.6 mm
    assert_close(
        min(top_x_values),
        -19e-3,
    )

    assert_close(
        max(top_x_values),
        -17e-3,
    )

    assert_close(
        min(top_y_values),
        21e-3,
    )

    assert_close(
        max(top_y_values),
        23e-3,
    )

    for z_value in top_z_values:
        assert_close(
            z_value,
            1.6e-3,
        )

    # Bottom first cell:
    # X = -35 mm to -33 mm
    # Y = 28 mm to 30 mm
    # Z = 0 mm
    assert_close(
        min(bottom_x_values),
        -35e-3,
    )

    assert_close(
        max(bottom_x_values),
        -33e-3,
    )

    assert_close(
        min(bottom_y_values),
        28e-3,
    )

    assert_close(
        max(bottom_y_values),
        30e-3,
    )

    for z_value in bottom_z_values:
        assert_close(
            z_value,
            0.0,
        )

    print("Result: PASS")


def test_fixed_bottom_port_region():
    print()
    print("=" * 65)
    print("Test 6: Fixed bottom port region")
    print("=" * 65)

    design = make_design_from_config(
        cfg
    )

    # Apply an all-zero vector. Every variable cell should
    # become empty, but the fixed port area must stay metal.
    vector = np.zeros(
        design.variable_count,
        dtype=float,
    )

    design.apply_vector(
        vector,
        threshold=0.5,
    )

    assert np.all(
        design.bottom_grid[
            13:17,
            0:3,
        ]
    ), (
        "The fixed bottom port region did not "
        "remain conductive."
    )

    assert np.all(
        design.bottom_grid[
            design.bottom_fixed_metal
        ]
    )

    print(
        "Bottom port-contact cells remain metal."
    )

    print("Result: PASS")


def main():
    test_shapes_and_counts()
    test_top_and_bottom_vector_split()
    test_copy_is_independent()
    test_rectangle_decomposition()
    test_surface_coordinates()
    test_fixed_bottom_port_region()

    print()
    print("=" * 65)
    print("ALL DUAL-GRID TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()