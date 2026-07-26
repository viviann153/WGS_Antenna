from __future__ import annotations

import hashlib
from typing import Any, Dict, Tuple

import numpy as np

import base_antenna_config as base_cfg

from illegal_and_polygon import repair_mask
from validator_updated_only import (
    validate_waffle_grid,
)


def _get_fixed_mask(
    design,
    side: str,
    shape: Tuple[int, int],
) -> np.ndarray:
    """
    Support either of these attribute names:

    top_fixed_mask
    top_fixed_metal_mask
    bottom_fixed_mask
    bottom_fixed_metal_mask
    """

    possible_names = (
        f"{side}_fixed_mask",
        f"{side}_fixed_metal_mask",
    )

    for name in possible_names:
        value = getattr(
            design,
            name,
            None,
        )

        if value is not None:
            mask = np.asarray(
                value,
                dtype=bool,
            )

            if mask.shape != shape:
                raise ValueError(
                    f"{name} has shape {mask.shape}, "
                    f"but the {side} grid has "
                    f"shape {shape}."
                )

            return mask

    return np.zeros(
        shape,
        dtype=bool,
    )


def _prepare_one_grid(
    grid,
    fixed_mask,
    *,
    side: str,
    repair_enabled: bool,
    max_passes: int,
    min_island_area: int,
    min_lake_area: int,
):
    """
    Prepare one top or bottom grid for HFSS.

    Valid grids are preserved exactly. Repair runs only
    when the initial grid fails validation.
    """

    original = np.asarray(
        grid,
        dtype=np.int8,
    )

    if original.ndim != 2:
        raise ValueError(
            f"{side} grid must be two-dimensional."
        )

    if not np.all(
        np.isin(
            original,
            [0, 1],
        )
    ):
        raise ValueError(
            f"{side} grid must contain only 0 and 1."
        )

    prepared = original.copy()

    fixed_mask = np.asarray(
        fixed_mask,
        dtype=bool,
    )

    if fixed_mask.shape != prepared.shape:
        raise ValueError(
            f"{side} fixed mask has shape "
            f"{fixed_mask.shape}, but the grid has "
            f"shape {prepared.shape}."
        )

    # Required border/feed/port cells always remain metal.
    prepared[fixed_mask] = 1

    before_validation = validate_waffle_grid(
        prepared.tolist(),
        require_single_component=True,
    )

    print()
    print(
        f"{side.upper()} grid before repair:"
    )
    print(
        "  Valid:",
        before_validation["is_valid"],
    )
    print(
        "  Isolated cells:",
        len(
            before_validation[
                "isolated_cells"
            ]
        ),
    )
    print(
        "  Diagonal touches:",
        len(
            before_validation[
                "diagonal_touches"
            ]
        ),
    )
    print(
        "  Metal components:",
        before_validation[
            "num_metal_components"
        ],
    )

    passes_used = 0

    # Do not smooth, fill holes, or remove features from an
    # antenna that already passes the required validation.
    if (
        repair_enabled
        and not before_validation["is_valid"]
    ):
        for pass_index in range(
            max_passes
        ):
            previous = prepared.copy()

            prepared = repair_mask(
                prepared,
                min_island_area=min_island_area,
                min_lake_area=min_lake_area,
                verbose=False,
            ).astype(np.int8)

            prepared[fixed_mask] = 1

            passes_used = (
                pass_index + 1
            )

            current_validation = (
                validate_waffle_grid(
                    prepared.tolist(),
                    require_single_component=True,
                )
            )

            print(
                f"{side.upper()} repair pass "
                f"{passes_used}: "
                f"valid="
                f"{current_validation['is_valid']}, "
                f"isolated="
                f"{len(current_validation['isolated_cells'])}, "
                f"diagonals="
                f"{len(current_validation['diagonal_touches'])}, "
                f"components="
                f"{current_validation['num_metal_components']}"
            )

            if current_validation[
                "is_valid"
            ]:
                break

            if np.array_equal(
                prepared,
                previous,
            ):
                break

    final_validation = validate_waffle_grid(
        prepared.tolist(),
        require_single_component=True,
    )

    if not final_validation[
        "is_valid"
    ]:
        raise ValueError(
            f"{side} grid is still invalid after "
            f"repair: "
            f"{final_validation['errors']}"
        )

    changed_count = int(
        np.count_nonzero(
            original != prepared
        )
    )

    metal_count = int(
        np.count_nonzero(
            prepared
        )
    )

    print(
        f"{side.upper()} grid passed final validation."
    )

    return prepared, {
        "side": side,
        "shape": [
            int(prepared.shape[0]),
            int(prepared.shape[1]),
        ],
        "cell_count": int(
            prepared.size
        ),
        "metal_count": (
            metal_count
        ),
        "metal_fraction": (
            metal_count
            / float(prepared.size)
        ),
        "changed_count": (
            changed_count
        ),
        "repair_passes": (
            passes_used
        ),
        "is_valid": bool(
            final_validation[
                "is_valid"
            ]
        ),
        "errors": list(
            final_validation[
                "errors"
            ]
        ),
        "isolated_cell_count": len(
            final_validation[
                "isolated_cells"
            ]
        ),
        "diagonal_touch_count": len(
            final_validation[
                "diagonal_touches"
            ]
        ),
        "metal_component_count": int(
            final_validation[
                "num_metal_components"
            ]
        ),
    }


def _geometry_hash(
    top_grid: np.ndarray,
    bottom_grid: np.ndarray,
) -> str:
    digest = hashlib.sha256()

    digest.update(
        str(top_grid.shape).encode("utf-8")
    )
    digest.update(top_grid.tobytes())

    digest.update(
        str(bottom_grid.shape).encode("utf-8")
    )
    digest.update(bottom_grid.tobytes())

    return digest.hexdigest()


def prepare_design_for_hfss(
    design,
    config=base_cfg,
):
    """
    Repair the exact design that HFSS will simulate and
    return JSON-serializable geometry statistics.
    """

    prepared_design = design.copy()

    repair_enabled = bool(
        getattr(
            config,
            "REPAIR_BEFORE_EXPORT",
            True,
        )
    )

    max_passes = int(
        getattr(
            config,
            "REPAIR_MAX_PASSES",
            5,
        )
    )

    min_island_area = int(
        getattr(
            config,
            "REPAIR_MIN_ISLAND_AREA",
            4,
        )
    )

    min_lake_area = int(
        getattr(
            config,
            "REPAIR_MIN_LAKE_AREA",
            2,
        )
    )

    top_grid = np.asarray(
        prepared_design.top_grid,
        dtype=np.int8,
    )

    bottom_grid = np.asarray(
        prepared_design.bottom_grid,
        dtype=np.int8,
    )

    top_fixed_mask = _get_fixed_mask(
        prepared_design,
        "top",
        top_grid.shape,
    )

    bottom_fixed_mask = _get_fixed_mask(
        prepared_design,
        "bottom",
        bottom_grid.shape,
    )

    prepared_top, top_stats = (
        _prepare_one_grid(
            top_grid,
            top_fixed_mask,
            side="top",
            repair_enabled=repair_enabled,
            max_passes=max_passes,
            min_island_area=min_island_area,
            min_lake_area=min_lake_area,
        )
    )

    prepared_bottom, bottom_stats = (
        _prepare_one_grid(
            bottom_grid,
            bottom_fixed_mask,
            side="bottom",
            repair_enabled=repair_enabled,
            max_passes=max_passes,
            min_island_area=min_island_area,
            min_lake_area=min_lake_area,
        )
    )

    prepared_design.top_grid = (
        prepared_top
    )

    prepared_design.bottom_grid = (
        prepared_bottom
    )

    total_cells = (
        prepared_top.size
        + prepared_bottom.size
    )

    total_metal = (
        np.count_nonzero(prepared_top)
        + np.count_nonzero(prepared_bottom)
    )

    changed_count = (
        top_stats["changed_count"]
        + bottom_stats["changed_count"]
    )

    variable_count = int(
        getattr(
            prepared_design,
            "variable_count",
            total_cells,
        )
    )

    combined_metal_fraction = (
        total_metal
        / float(total_cells)
    )

    metadata: Dict[str, Any] = {
        "top": top_stats,
        "bottom": bottom_stats,
        "total_cell_count": int(total_cells),
        "variable_count": variable_count,
        "total_metal_count": int(total_metal),
        "combined_metal_fraction": float(
            combined_metal_fraction
        ),
        "transparency_fraction": float(
            1.0 - combined_metal_fraction
        ),
        "repair_changed_count": int(
            changed_count
        ),
        "repair_fraction": float(
            changed_count
            / float(max(1, variable_count))
        ),
        "geometry_hash": _geometry_hash(
            prepared_top,
            prepared_bottom,
        ),
    }

    return prepared_design, metadata