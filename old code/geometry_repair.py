from typing import Any
import random

from validator_updated_only import (
    validate_wgs_particle,
    wgs_to_rect_grid,
)


def is_local_geometry_valid(grid, i, j):
    """
    Check the small local area around grid[i][j].
    Returns False if it finds an illegal diagonal-only touch.
    """

    rows = len(grid)
    cols = len(grid[0])

    for r in range(i - 1, i + 1):
        for c in range(j - 1, j + 1):

            if r < 0 or c < 0:
                continue

            if r + 1 >= rows or c + 1 >= cols:
                continue

            top_left = int(bool(grid[r][c]))
            top_right = int(bool(grid[r][c + 1]))
            bottom_left = int(bool(grid[r + 1][c]))
            bottom_right = int(bool(grid[r + 1][c + 1]))

            # Illegal:
            # 1 0
            # 0 1
            if top_left == 1 and bottom_right == 1 and top_right == 0 and bottom_left == 0:
                return False

            # Illegal:
            # 0 1
            # 1 0
            if top_right == 1 and bottom_left == 1 and top_left == 0 and bottom_right == 0:
                return False

    return True


def safe_mutate(particle: Any, alpha: float = 0.02) -> Any:
    """
    Mutate only a small percentage of mutable cells.
    Reject mutations that immediately create local diagonal problems.
    """

    for i in range(len(particle.map_mask)):
        for j in range(len(particle.map_mask[i])):

            if not particle.map_mask[i][j]:
                continue

            if random.random() >= alpha:
                continue

            old_value = particle.conductor_grid[i][j]
            particle.conductor_grid[i][j] = not old_value

            grid = wgs_to_rect_grid(particle)

            if not is_local_geometry_valid(grid, i, j):
                particle.conductor_grid[i][j] = old_value

    return particle


def set_wgs_cell(particle: Any, cell: tuple[int, int], value: bool) -> None:
    """
    Turn one WGS cell on/off using map_grid coordinates.
    """

    i, j = cell

    if particle.map_grid[i][j] == "X":
        return

    conductor_j = 0

    for col in range(len(particle.map_grid[i])):
        if particle.map_grid[i][col] == "X":
            continue

        if col == j:
            particle.conductor_grid[i][conductor_j] = bool(value)
            return

        conductor_j += 1


def repair_wgs_particle(particle: Any, max_iterations: int = 20) -> Any:
    """
    Repair illegal WGS geometry while preserving more metal.

    This version:
    1. Allows multiple separated metal patches.
    2. Removes only isolated single metal cells.
    3. Fixes illegal diagonal touches by deleting one diagonal cell.

    It does NOT delete all disconnected components.
    """

    for _ in range(max_iterations):
        report = validate_wgs_particle(
            particle,
            require_single_component=False,
        )

        diagonal_touches = report["diagonal_touches"]
        isolated_cells = report["isolated_cells"]

        if not isolated_cells and not diagonal_touches:
            return particle

        changed = False

        # Remove isolated single metal cells.
        for cell in isolated_cells:
            set_wgs_cell(particle, cell, False)
            changed = True

        # Remove one metal cell from each illegal diagonal touch.
        for bad in diagonal_touches:
            cells = bad["metal_cells"]

            if cells:
                set_wgs_cell(particle, cells[0], False)
                changed = True

        if not changed:
            break

    return particle