"""Planar, double-sided WGS design model for a Plexiglas antenna substrate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np

from validator_updated_only import validate_waffle_grid

try:
    from illegal_and_polygon import repair_mask
except Exception:  # repair is optional during isolated unit tests
    repair_mask = None

Rect = Tuple[int, int, int, int]


def _positive_float(value, name: str) -> float:
    if value is None:
        raise ValueError(f"{name} is not configured in base_antenna_config.py.")
    value = float(value)
    if value <= 0.0:
        raise ValueError(f"{name} must be greater than zero; received {value}.")
    return value


def _grid_count(size_m: float, cell_size_m: float, name: str) -> int:
    raw = size_m / cell_size_m
    count = int(round(raw))
    if count < 1:
        raise ValueError(f"{name} must contain at least one cell.")
    if not np.isclose(raw, count, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"{name}={size_m:g} m is not evenly divisible by "
            f"CELL_SIZE_M={cell_size_m:g} m. The ratio is {raw:g}."
        )
    return count


def _fixed_mask(rows: int, cols: int, border: int, rects: Iterable[Rect]) -> np.ndarray:
    fixed = np.zeros((rows, cols), dtype=bool)
    border = int(border)
    if border < 0:
        raise ValueError("Fixed border cells cannot be negative.")
    if border:
        border = min(border, rows, cols)
        fixed[:border, :] = True
        fixed[-border:, :] = True
        fixed[:, :border] = True
        fixed[:, -border:] = True

    for rect in rects:
        if len(rect) != 4:
            raise ValueError(f"Fixed rectangle must have four indexes: {rect!r}")
        r0, r1, c0, c1 = map(int, rect)
        if not (0 <= r0 < r1 <= rows and 0 <= c0 < c1 <= cols):
            raise ValueError(
                f"Fixed rectangle {rect!r} is outside the {rows}x{cols} grid."
            )
        fixed[r0:r1, c0:c1] = True
    return fixed


@dataclass
class PlanarWGSDesign:
    # -----------------------------------------------------
    # Top-patch dimensions
    # -----------------------------------------------------

    top_length_m: float
    top_width_m: float
    top_cell_size_m: float

    # -----------------------------------------------------
    # Bottom-ground dimensions
    # -----------------------------------------------------

    bottom_length_m: float
    bottom_width_m: float
    bottom_cell_size_m: float

    # -----------------------------------------------------
    # Substrate
    # -----------------------------------------------------

    thickness_m: float

    # -----------------------------------------------------
    # Metal grids
    # -----------------------------------------------------

    top_grid: np.ndarray
    bottom_grid: np.ndarray

    # -----------------------------------------------------
    # Cells controlled by PSO
    # -----------------------------------------------------

    top_variable_mask: np.ndarray
    bottom_variable_mask: np.ndarray

    # -----------------------------------------------------
    # Cells that must always remain metal
    # -----------------------------------------------------

    top_fixed_metal: np.ndarray
    bottom_fixed_metal: np.ndarray

    def __post_init__(self) -> None:
        """
        Normalize the dimensions and NumPy arrays after the
        dataclass has been created.
        """

        self.top_length_m = float(
            self.top_length_m
        )

        self.top_width_m = float(
            self.top_width_m
        )

        self.top_cell_size_m = float(
            self.top_cell_size_m
        )

        self.bottom_length_m = float(
            self.bottom_length_m
        )

        self.bottom_width_m = float(
            self.bottom_width_m
        )

        self.bottom_cell_size_m = float(
            self.bottom_cell_size_m
        )

        self.thickness_m = float(
            self.thickness_m
        )

        self.top_grid = np.asarray(
            self.top_grid,
            dtype=bool,
        ).copy()

        self.bottom_grid = np.asarray(
            self.bottom_grid,
            dtype=bool,
        ).copy()

        self.top_variable_mask = np.asarray(
            self.top_variable_mask,
            dtype=bool,
        ).copy()

        self.bottom_variable_mask = np.asarray(
            self.bottom_variable_mask,
            dtype=bool,
        ).copy()

        self.top_fixed_metal = np.asarray(
            self.top_fixed_metal,
            dtype=bool,
        ).copy()

        self.bottom_fixed_metal = np.asarray(
            self.bottom_fixed_metal,
            dtype=bool,
        ).copy()

        self._validate_dimensions()
        self._validate_shapes()
        self.apply_fixed_metal()

    def _validate_dimensions(self) -> None:
        """
        Verify that all physical dimensions are positive.
        """

        dimensions = {
            "top_length_m": self.top_length_m,
            "top_width_m": self.top_width_m,
            "top_cell_size_m": self.top_cell_size_m,
            "bottom_length_m": self.bottom_length_m,
            "bottom_width_m": self.bottom_width_m,
            "bottom_cell_size_m": self.bottom_cell_size_m,
            "thickness_m": self.thickness_m,
        }

        for name, value in dimensions.items():
            if value <= 0.0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

    def _validate_shapes(self) -> None:
        """
        Confirm that each grid and its masks have matching
        shapes.
        """

        if (
            self.top_grid.shape
            != self.top_variable_mask.shape
        ):
            raise ValueError(
                "top_grid and top_variable_mask "
                "must have the same shape."
            )

        if (
            self.top_grid.shape
            != self.top_fixed_metal.shape
        ):
            raise ValueError(
                "top_grid and top_fixed_metal "
                "must have the same shape."
            )

        if (
            self.bottom_grid.shape
            != self.bottom_variable_mask.shape
        ):
            raise ValueError(
                "bottom_grid and bottom_variable_mask "
                "must have the same shape."
            )

        if (
            self.bottom_grid.shape
            != self.bottom_fixed_metal.shape
        ):
            raise ValueError(
                "bottom_grid and bottom_fixed_metal "
                "must have the same shape."
            )

        if self.top_grid.ndim != 2:
            raise ValueError(
                "top_grid must be two-dimensional."
            )

        if self.bottom_grid.ndim != 2:
            raise ValueError(
                "bottom_grid must be two-dimensional."
            )

    # -----------------------------------------------------
    # Grid shapes
    # -----------------------------------------------------

    @property
    def top_shape(self) -> Tuple[int, int]:
        return tuple(self.top_grid.shape)

    @property
    def bottom_shape(self) -> Tuple[int, int]:
        return tuple(self.bottom_grid.shape)

    # -----------------------------------------------------
    # PSO variable counts
    # -----------------------------------------------------

    @property
    def top_variable_count(self) -> int:
        return int(
            np.count_nonzero(
                self.top_variable_mask
            )
        )

    @property
    def bottom_variable_count(self) -> int:
        return int(
            np.count_nonzero(
                self.bottom_variable_mask
            )
        )

    @property
    def variable_count(self) -> int:
        return (
            self.top_variable_count
            + self.bottom_variable_count
        )

    # -----------------------------------------------------
    # PSO vector locations
    # -----------------------------------------------------

    @property
    def top_vector_slice(self) -> slice:
        return slice(
            0,
            self.top_variable_count,
        )

    @property
    def bottom_vector_slice(self) -> slice:
        return slice(
            self.top_variable_count,
            self.variable_count,
        )

    # -----------------------------------------------------
    # Fixed-metal enforcement
    # -----------------------------------------------------

    def apply_fixed_metal(self) -> None:
        """
        Force all required feed, border, and port cells to
        remain metal.
        """

        self.top_grid[
            self.top_fixed_metal
        ] = True

        self.bottom_grid[
            self.bottom_fixed_metal
        ] = True

    # -----------------------------------------------------
    # Copy
    # -----------------------------------------------------

    def copy(self) -> "PlanarWGSDesign":
        return PlanarWGSDesign(
            top_length_m=self.top_length_m,
            top_width_m=self.top_width_m,
            top_cell_size_m=(
                self.top_cell_size_m
            ),

            bottom_length_m=(
                self.bottom_length_m
            ),
            bottom_width_m=(
                self.bottom_width_m
            ),
            bottom_cell_size_m=(
                self.bottom_cell_size_m
            ),

            thickness_m=self.thickness_m,

            top_grid=self.top_grid.copy(),
            bottom_grid=self.bottom_grid.copy(),

            top_variable_mask=(
                self.top_variable_mask.copy()
            ),

            bottom_variable_mask=(
                self.bottom_variable_mask.copy()
            ),

            top_fixed_metal=(
                self.top_fixed_metal.copy()
            ),

            bottom_fixed_metal=(
                self.bottom_fixed_metal.copy()
            ),
        )

    # -----------------------------------------------------
    # Apply PSO vector
    # -----------------------------------------------------

    def apply_vector(
        self,
        vector: Sequence[float],
        threshold: float = 0.5,
    ) -> None:
        """
        Apply the first portion of the PSO vector to the top
        surface and the second portion to the bottom surface.
        """

        values = np.asarray(
            vector,
            dtype=float,
        ).reshape(-1)

        if len(values) != self.variable_count:
            raise ValueError(
                f"Expected {self.variable_count} PSO "
                f"values, received {len(values)}."
            )

        top_values = values[
            self.top_vector_slice
        ]

        bottom_values = values[
            self.bottom_vector_slice
        ]

        if self.top_variable_count > 0:
            self.top_grid[
                self.top_variable_mask
            ] = (
                top_values >= float(threshold)
            )

        if self.bottom_variable_count > 0:
            self.bottom_grid[
                self.bottom_variable_mask
            ] = (
                bottom_values >= float(threshold)
            )

        self.apply_fixed_metal()

    # -----------------------------------------------------
    # Repair
    # -----------------------------------------------------

    def repair(self) -> None:
        """
        Repair the top and bottom grids independently.
        """

        if repair_mask is None:
            raise RuntimeError(
                "illegal_and_polygon.repair_mask "
                "could not be imported."
            )

        surfaces = (
            (
                "top",
                self.top_grid,
                self.top_variable_mask,
                self.top_fixed_metal,
            ),
            (
                "bottom",
                self.bottom_grid,
                self.bottom_variable_mask,
                self.bottom_fixed_metal,
            ),
        )

        for (
            side,
            grid,
            variable_mask,
            fixed_mask,
        ) in surfaces:
            if not variable_mask.any():
                grid[fixed_mask] = True
                continue

            repaired = repair_mask(
                grid.astype(int),
                verbose=False,
            )

            repaired = np.asarray(
                repaired,
                dtype=bool,
            )

            if repaired.shape != grid.shape:
                raise ValueError(
                    f"Repair changed the {side} grid "
                    f"shape from {grid.shape} "
                    f"to {repaired.shape}."
                )

            repaired[
                fixed_mask
            ] = True

            grid[:, :] = repaired

        self.apply_fixed_metal()

    # -----------------------------------------------------
    # Validation
    # -----------------------------------------------------

    def validation_report(
        self,
        require_single_component: bool = True,
    ) -> dict:
        return {
            "top": validate_waffle_grid(
                self.top_grid.astype(
                    int
                ).tolist(),
                require_single_component=(
                    require_single_component
                ),
            ),

            "bottom": validate_waffle_grid(
                self.bottom_grid.astype(
                    int
                ).tolist(),
                require_single_component=(
                    require_single_component
                ),
            ),
        }

    # -----------------------------------------------------
    # Metal percentages
    # -----------------------------------------------------

    def metal_fraction(self) -> dict:
        top_metal = int(
            np.count_nonzero(
                self.top_grid
            )
        )

        bottom_metal = int(
            np.count_nonzero(
                self.bottom_grid
            )
        )

        total_metal = (
            top_metal
            + bottom_metal
        )

        total_cells = (
            self.top_grid.size
            + self.bottom_grid.size
        )

        return {
            "top": (
                top_metal
                / self.top_grid.size
            ),

            "bottom": (
                bottom_metal
                / self.bottom_grid.size
            ),

            "combined": (
                total_metal
                / total_cells
            ),
        }


def make_design_from_config(
    config,
) -> PlanarWGSDesign:
    """
    Build separate top-patch and bottom-ground grids from
    base_antenna_config.py.
    """

    # -----------------------------------------------------
    # Read top dimensions
    # -----------------------------------------------------

    top_length = _positive_float(
        config.TOP_LENGTH_M,
        "TOP_LENGTH_M",
    )

    top_width = _positive_float(
        config.TOP_WIDTH_M,
        "TOP_WIDTH_M",
    )

    top_cell = _positive_float(
        config.TOP_CELL_SIZE_M,
        "TOP_CELL_SIZE_M",
    )

    # -----------------------------------------------------
    # Read bottom dimensions
    # -----------------------------------------------------

    bottom_length = _positive_float(
        config.BOTTOM_LENGTH_M,
        "BOTTOM_LENGTH_M",
    )

    bottom_width = _positive_float(
        config.BOTTOM_WIDTH_M,
        "BOTTOM_WIDTH_M",
    )

    bottom_cell = _positive_float(
        config.BOTTOM_CELL_SIZE_M,
        "BOTTOM_CELL_SIZE_M",
    )

    thickness = _positive_float(
        config.SUBSTRATE_THICKNESS_M,
        "SUBSTRATE_THICKNESS_M",
    )

    # -----------------------------------------------------
    # Calculate separate grid shapes
    # -----------------------------------------------------

    top_rows = _grid_count(
        top_width,
        top_cell,
        "TOP_WIDTH_M",
    )

    top_columns = _grid_count(
        top_length,
        top_cell,
        "TOP_LENGTH_M",
    )

    bottom_rows = _grid_count(
        bottom_width,
        bottom_cell,
        "BOTTOM_WIDTH_M",
    )

    bottom_columns = _grid_count(
        bottom_length,
        bottom_cell,
        "BOTTOM_LENGTH_M",
    )

    # -----------------------------------------------------
    # Build fixed-metal masks
    # -----------------------------------------------------

    top_fixed = _fixed_mask(
        top_rows,
        top_columns,
        getattr(
            config,
            "TOP_FIXED_BORDER_CELLS",
            0,
        ),
        getattr(
            config,
            "TOP_FIXED_METAL_RECTS",
            (),
        ),
    )

    bottom_fixed = _fixed_mask(
        bottom_rows,
        bottom_columns,
        getattr(
            config,
            "BOTTOM_FIXED_BORDER_CELLS",
            0,
        ),
        getattr(
            config,
            "BOTTOM_FIXED_METAL_RECTS",
            (),
        ),
    )

    # -----------------------------------------------------
    # Decide which surfaces PSO controls
    # -----------------------------------------------------

    optimize_top = bool(
        getattr(
            config,
            "OPTIMIZE_TOP",
            True,
        )
    )

    optimize_bottom = bool(
        getattr(
            config,
            "OPTIMIZE_BOTTOM",
            True,
        )
    )

    # -----------------------------------------------------
    # Create initial metal grids
    # -----------------------------------------------------

    top_default_metal = bool(
        getattr(
            config,
            "TOP_DEFAULT_METAL",
            True,
        )
    )

    bottom_default_metal = bool(
        getattr(
            config,
            "BOTTOM_DEFAULT_METAL",
            True,
        )
    )

    top_grid = np.full(
        (top_rows, top_columns),
        top_default_metal,
        dtype=bool,
    )

    bottom_grid = np.full(
        (bottom_rows, bottom_columns),
        bottom_default_metal,
        dtype=bool,
    )

    # -----------------------------------------------------
    # Create independent PSO masks
    # -----------------------------------------------------

    top_variable = np.full(
        (top_rows, top_columns),
        optimize_top,
        dtype=bool,
    )

    bottom_variable = np.full(
        (bottom_rows, bottom_columns),
        optimize_bottom,
        dtype=bool,
    )

    # Fixed metal cannot be modified by PSO.
    top_variable[
        top_fixed
    ] = False

    bottom_variable[
        bottom_fixed
    ] = False

    # Required cells must begin as metal.
    top_grid[
        top_fixed
    ] = True

    bottom_grid[
        bottom_fixed
    ] = True

    design = PlanarWGSDesign(
        top_length_m=top_length,
        top_width_m=top_width,
        top_cell_size_m=top_cell,

        bottom_length_m=bottom_length,
        bottom_width_m=bottom_width,
        bottom_cell_size_m=bottom_cell,

        thickness_m=thickness,

        top_grid=top_grid,
        bottom_grid=bottom_grid,

        top_variable_mask=top_variable,
        bottom_variable_mask=bottom_variable,

        top_fixed_metal=top_fixed,
        bottom_fixed_metal=bottom_fixed,
    )

    print()
    print("Created dual-surface WGS design:")
    print(
        "  Top shape:",
        design.top_shape,
    )
    print(
        "  Bottom shape:",
        design.bottom_shape,
    )
    print(
        "  Top variables:",
        design.top_variable_count,
    )
    print(
        "  Bottom variables:",
        design.bottom_variable_count,
    )
    print(
        "  Total variables:",
        design.variable_count,
    )

    return design