"""Export a double-sided planar WGS design onto an existing HFSS base antenna."""

from __future__ import annotations

import os
import re
from typing import Iterable, List, Sequence, Tuple

import numpy as np

import ansys_config as ansys_cfg
import base_antenna_config as base_cfg
from planar_wgs import PlanarWGSDesign

from illegal_and_polygon import repair_mask
from validator_updated_only import validate_waffle_grid

Point3D = Tuple[float, float, float]
GridRect = Tuple[int, int, int, int]


def _safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_]", "_", str(text))
    if not text:
        return "obj"
    return "obj_" + text if text[0].isdigit() else text


def _hfss_length(value_m: float, unit: str = "mm") -> str:
    scales = {"m": 1.0, "mm": 1e3, "um": 1e6}
    if unit not in scales:
        raise ValueError("unit must be 'm', 'mm', or 'um'.")
    suffix = unit
    value = float(value_m) * scales[unit]
    if abs(value) < 1e-15:
        value = 0.0
    return f"{value:.12g}{suffix}"


def _orthonormal_basis(config=base_cfg) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center = np.asarray(config.SUBSTRATE_CENTER_M, dtype=float)
    u = np.asarray(config.LENGTH_AXIS, dtype=float)
    v = np.asarray(config.WIDTH_AXIS, dtype=float)
    n_requested = np.asarray(config.NORMAL_AXIS, dtype=float)

    if center.shape != (3,) or u.shape != (3,) or v.shape != (3,) or n_requested.shape != (3,):
        raise ValueError("Center and all axis vectors must contain exactly three values.")

    for name, axis in (("LENGTH_AXIS", u), ("WIDTH_AXIS", v), ("NORMAL_AXIS", n_requested)):
        norm = np.linalg.norm(axis)
        if norm <= 1e-12:
            raise ValueError(f"{name} cannot be a zero vector.")
        axis /= norm

    if abs(float(np.dot(u, v))) > 1e-6:
        raise ValueError("LENGTH_AXIS and WIDTH_AXIS must be perpendicular.")

    n = np.cross(u, v)
    n /= np.linalg.norm(n)
    n_requested /= np.linalg.norm(n_requested)

    if abs(float(np.dot(n, n_requested))) < 0.999:
        raise ValueError(
            "NORMAL_AXIS must be parallel to cross(LENGTH_AXIS, WIDTH_AXIS). "
            "Reverse WIDTH_AXIS if the normal points the wrong way."
        )
    if float(np.dot(n, n_requested)) < 0.0:
        n = -n

    return center, u, v, n


def local_to_global(point: Point3D, config=base_cfg) -> Point3D:
    center, u, v, n = _orthonormal_basis(config)
    x, y, z = map(float, point)
    out = center + x * u + y * v + z * n
    return tuple(float(value) for value in out)


def grid_to_rectangles(grid: np.ndarray) -> List[GridRect]:
    """Greedy, hole-safe rectangle decomposition of a binary metal grid."""
    remaining = np.asarray(grid, dtype=bool).copy()
    rows, cols = remaining.shape
    rectangles: List[GridRect] = []

    for r0 in range(rows):
        for c0 in range(cols):
            if not remaining[r0, c0]:
                continue

            c1 = c0
            while c1 < cols and remaining[r0, c1]:
                c1 += 1

            r1 = r0 + 1
            while r1 < rows and np.all(remaining[r1, c0:c1]):
                r1 += 1

            rectangles.append((r0, r1, c0, c1))
            remaining[r0:r1, c0:c1] = False

    return rectangles


def rectangle_points(
    design: PlanarWGSDesign,
    rect: GridRect,
    side: str,
    config=base_cfg,
) -> List[Point3D]:
    """
    Convert one grid rectangle into four HFSS coordinates.

    The top and bottom surfaces can have different physical
    dimensions and different grid shapes.
    """

    r0, r1, c0, c1 = rect

    surface_offset = float(
        getattr(
            config,
            "SURFACE_OFFSET_M",
            0.0,
        )
    )

    # -----------------------------------------------------
    # Select the correct dimensions for this surface
    # -----------------------------------------------------

    if side == "top":
        rows, columns = design.top_shape

        surface_length_m = (
            design.top_length_m
        )

        surface_width_m = (
            design.top_width_m
        )

        z_local = (
            design.thickness_m / 2.0
            + surface_offset
        )

    elif side == "bottom":
        rows, columns = design.bottom_shape

        surface_length_m = (
            design.bottom_length_m
        )

        surface_width_m = (
            design.bottom_width_m
        )

        z_local = (
            -design.thickness_m / 2.0
            - surface_offset
        )

    else:
        raise ValueError(
            "side must be 'top' or 'bottom'."
        )

    # -----------------------------------------------------
    # Validate rectangle grid coordinates
    # -----------------------------------------------------

    if not (
        0 <= r0 < r1 <= rows
        and
        0 <= c0 < c1 <= columns
    ):
        raise ValueError(
            f"Invalid {side} rectangle {rect} "
            f"for grid shape {(rows, columns)}."
        )

    # -----------------------------------------------------
    # Calculate the physical size of one grid cell
    # -----------------------------------------------------

    cell_length_m = (
        surface_length_m / columns
    )

    cell_width_m = (
        surface_width_m / rows
    )

    # Check that calculated cell dimensions match the
    # configured cell size.
    if side == "top":
        expected_cell_size_m = (
            design.top_cell_size_m
        )
    else:
        expected_cell_size_m = (
            design.bottom_cell_size_m
        )

    if not np.isclose(
        cell_length_m,
        expected_cell_size_m,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            f"{side} X cell size mismatch: "
            f"calculated {cell_length_m}, "
            f"expected {expected_cell_size_m}."
        )

    if not np.isclose(
        cell_width_m,
        expected_cell_size_m,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            f"{side} Y cell size mismatch: "
            f"calculated {cell_width_m}, "
            f"expected {expected_cell_size_m}."
        )

    # -----------------------------------------------------
    # Convert grid indices to local physical coordinates
    # -----------------------------------------------------

    x0 = (
        -surface_length_m / 2.0
        + c0 * cell_length_m
    )

    x1 = (
        -surface_length_m / 2.0
        + c1 * cell_length_m
    )

    # Grid row zero is located at the positive Y edge.
    y1 = (
        surface_width_m / 2.0
        - r0 * cell_width_m
    )

    y0 = (
        surface_width_m / 2.0
        - r1 * cell_width_m
    )

    # -----------------------------------------------------
    # Build the polygon in the proper orientation
    # -----------------------------------------------------

    if side == "top":
        local_points = [
            (x0, y1, z_local),
            (x1, y1, z_local),
            (x1, y0, z_local),
            (x0, y0, z_local),
        ]

    else:
        # Reverse the bottom point ordering so its normal
        # faces in the opposite direction.
        local_points = [
            (x0, y0, z_local),
            (x1, y0, z_local),
            (x1, y1, z_local),
            (x0, y1, z_local),
        ]

    # Transform from the antenna's local coordinate system
    # into the HFSS global coordinate system.
    return [
        local_to_global(
            point,
            config,
        )
        for point in local_points
    ]


def _point_block(point: Point3D, unit: str) -> str:
    x, y, z = point
    return (
        '["NAME:PLPoint", "X:=", %r, "Y:=", %r, "Z:=", %r]'
        % (_hfss_length(x, unit), _hfss_length(y, unit), _hfss_length(z, unit))
    )


def _segment_block(index: int) -> str:
    return '["NAME:PLSegment", "SegmentType:=", "Line", "StartIndex:=", %d, "NoOfPoints:=", 2]' % index


def _polyline_sheet(name: str, points: Sequence[Point3D], material: str, color: str, transparency: float, unit: str) -> str:
    point_blocks = ",\n            ".join(_point_block(point, unit) for point in points)
    segment_blocks = ",\n            ".join(_segment_block(i) for i in range(len(points)))
    material_value = '\\"%s\\"' % material
    return '''oEditor.CreatePolyline(
    [
        "NAME:PolylineParameters",
        "IsPolylineCovered:=", True,
        "IsPolylineClosed:=", True,
        ["NAME:PolylinePoints",
            %s
        ],
        ["NAME:PolylineSegments",
            %s
        ],
        ["NAME:PolylineXSection", "XSectionType:=", "None", "XSectionOrient:=", "Auto",
         "XSectionWidth:=", "0mm", "XSectionTopWidth:=", "0mm", "XSectionHeight:=", "0mm",
         "XSectionNumSegments:=", "0", "XSectionBendType:=", "Corner"]
    ],
    [
        "NAME:Attributes", "Name:=", %r, "Flags:=", "", "Color:=", %r,
        "Transparency:=", %s, "PartCoordinateSystem:=", "Global", "UDMId:=", "",
        "MaterialValue:=", "%s", "SolveInside:=", False, "ShellElement:=", False,
        "ShellElementThickness:=", "0mm", "IsMaterialEditable:=", True,
        "UseMaterialAppearance:=", False
    ])''' % (point_blocks, segment_blocks, _safe_name(name), color, repr(float(transparency)), material_value)


def _script_header() -> str:
    return '''# Auto-generated by planar_wgs_to_ansys.py
# Run this file inside Ansys Electronics Desktop / HFSS.
# pyright: reportMissingImports=false
# pyright: reportUndefinedVariable=false

import ScriptEnv
ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
oDesktop.RestoreWindow()

project_name = %r
project_path = %r
design_name = %r
open_projects = list(oDesktop.GetProjectList())
if project_name not in open_projects:
    oDesktop.OpenProject(project_path)
oProject = oDesktop.SetActiveProject(project_name)
if oProject is None:
    raise Exception("Could not activate project: " + project_name)
oDesign = oProject.SetActiveDesign(design_name)
if oDesign is None:
    raise Exception("Could not activate design: " + design_name)
oEditor = oDesign.SetActiveEditor("3D Modeler")
''' % (ansys_cfg.PROJECT_NAME, ansys_cfg.PROJECT_PATH, ansys_cfg.DESIGN_NAME)


def _delete_prefix_block(prefix: str) -> str:
    return '''
# Delete the waffle geometry from the previously evaluated candidate.
try:
    old_objects = list(oEditor.GetMatchedObjectName(%r))
    if old_objects:
        oEditor.Delete(["NAME:Selections", "Selections:=", ",".join(old_objects)])
except Exception as exc:
    print("Could not delete previous WGS objects:", exc)
''' % (_safe_name(prefix) + "*",)


def _delete_named_objects_block(names: Iterable[str]) -> str:
    names = tuple(str(name) for name in names if str(name).strip())
    if not names:
        return "\n# No continuous template conductor objects configured for deletion.\n"
    return '''
# Remove the original continuous conductor layers so they do not fill the waffle holes.
for object_name in %r:
    try:
        matched = list(oEditor.GetMatchedObjectName(object_name))
        if matched:
            oEditor.Delete(["NAME:Selections", "Selections:=", ",".join(matched)])
            print("Deleted template conductor:", object_name)
    except Exception as exc:
        print("Could not delete template conductor", object_name, exc)
''' % (names,)


def build_perfect_e_script(
    object_prefix,
    config,
):
    """
    Generate HFSS commands that assign one Perfect E
    boundary to all generated WGS sheet objects.
    """

    auto_assign = bool(
        getattr(
            config,
            "AUTO_ASSIGN_PERFECT_E",
            True,
        )
    )

    if not auto_assign:
        return (
            "\n# Automatic Perfect E assignment disabled.\n"
        )

    boundary_name = str(
        getattr(
            config,
            "PERFECT_E_BOUNDARY_NAME",
            "WGS_Generated_PerfectE",
        )
    )

    return f'''
# ---------------------------------------------------------
# Automatically assign Perfect E to generated WGS sheets
# ---------------------------------------------------------

oBoundarySetup = oDesign.GetModule(
    "BoundarySetup"
)

boundary_name = {boundary_name!r}
generated_prefix = {object_prefix!r}

# Remove the previous generated boundary.
try:
    oBoundarySetup.DeleteBoundaries(
        [boundary_name]
    )

    print(
        "Deleted previous boundary:",
        boundary_name,
    )

except Exception:
    print(
        "Previous generated boundary was not found:",
        boundary_name,
    )


# Find every object created for this candidate.
generated_objects = list(
    oEditor.GetMatchedObjectName(
        generated_prefix + "*"
    )
)

print(
    "Generated conductor objects:",
    generated_objects,
)

if not generated_objects:
    raise Exception(
        "No generated WGS objects were found with prefix: "
        + generated_prefix
    )


# Assign one Perfect E boundary to all generated sheets.
oBoundarySetup.AssignPerfectE(
    [
        "NAME:" + boundary_name,
        "Objects:=",
        generated_objects,
        "InfGroundPlane:=",
        False,
    ]
)

print(
    "Assigned Perfect E boundary",
    boundary_name,
    "to",
    len(generated_objects),
    "generated objects.",
)
'''

def build_automation_tail(
    generated_object_names,
) -> str:
    """
    Build the generated HFSS commands that analyze the
    design, export both reports, log progress, and close AEDT.
    """

    output_directory = os.path.dirname(
        ansys_cfg.DONE_FILE
    )

    automation_log = os.path.join(
        output_directory,
        "automation_log.txt",
    )

    error_log = os.path.join(
        output_directory,
        "hfss_error.txt",
    )

    return f'''
# ---------------------------------------------------------
# Automatic HFSS simulation and report export
# ---------------------------------------------------------

import os
import traceback

generated_objects = {generated_object_names!r}

output_directory = {output_directory!r}
automation_log_path = {automation_log!r}
error_log_path = {error_log!r}
completion_file_path = {ansys_cfg.DONE_FILE!r}

if not os.path.isdir(output_directory):
    os.makedirs(output_directory)


def write_log(message):
    with open(
        automation_log_path,
        "a"
    ) as log_file:
        log_file.write(
            str(message) + "\\n"
        )


write_log("")
write_log("=" * 60)
write_log("Automation tail started.")
write_log(
    "Generated object count: "
    + str(len(generated_objects))
)

try:
    # -----------------------------------------------------
    # Save candidate geometry
    # -----------------------------------------------------

    write_log("Saving project before analysis.")

    oProject.Save()

    # -----------------------------------------------------
    # Analyze the HFSS design
    # -----------------------------------------------------

    write_log("Starting HFSS analysis.")

    oDesign.AnalyzeAll()

    write_log("HFSS analysis completed.")

    # -----------------------------------------------------
    # Access HFSS reports
    # -----------------------------------------------------

    write_log("Getting ReportSetup module.")

    oReportSetup = oDesign.GetModule(
        "ReportSetup"
    )

    # -----------------------------------------------------
    # Export S11
    # -----------------------------------------------------

    write_log(
        "Exporting S11 report: "
        + {ansys_cfg.REPORT_NAME!r}
    )

    oReportSetup.ExportToFile(
        {ansys_cfg.REPORT_NAME!r},
        {ansys_cfg.EXPORT_CSV!r},
        False
    )

    write_log("S11 export completed.")

    # -----------------------------------------------------
    # Export gain
    # -----------------------------------------------------

    write_log(
        "Exporting gain report: "
        + {ansys_cfg.GAIN_REPORT_NAME!r}
    )

    oReportSetup.ExportToFile(
        {ansys_cfg.GAIN_REPORT_NAME!r},
        {ansys_cfg.EXPORT_GAIN_CSV!r},
        False
    )

    write_log("Gain export completed.")

    # -----------------------------------------------------
    # Verify both CSV files
    # -----------------------------------------------------

    if not os.path.exists(
        {ansys_cfg.EXPORT_CSV!r}
    ):
        raise Exception(
            "S11 CSV does not exist after export."
        )

    if not os.path.exists(
        {ansys_cfg.EXPORT_GAIN_CSV!r}
    ):
        raise Exception(
            "Gain CSV does not exist after export."
        )

    write_log("Both CSV files were verified.")

    # -----------------------------------------------------
    # Create completion marker only after success
    # -----------------------------------------------------

    with open(
        completion_file_path,
        "w"
    ) as completion_file:
        completion_file.write(
            "HFSS simulation and exports completed."
        )

    write_log("Completion marker created.")
    write_log("Candidate completed successfully.")

except Exception as exc:
    error_text = (
        "HFSS candidate failed:\\n"
        + str(exc)
        + "\\n\\n"
        + traceback.format_exc()
    )

    write_log(error_text)

    with open(
        error_log_path,
        "w"
    ) as error_file:
        error_file.write(
            error_text
        )

    raise

finally:
    try:
        write_log("Saving project before closing.")
        oProject.Save()
    except Exception as save_exc:
        write_log(
            "Project save failed: "
            + str(save_exc)
        )

    try:
        write_log("Closing ANSYS.")
        oDesktop.QuitApplication()
    except Exception as close_exc:
        write_log(
            "ANSYS close failed: "
            + str(close_exc)
        )

# ---------------------------------------------------------
# Automatic HFSS simulation and CSV export
# ---------------------------------------------------------

generated_objects = {generated_object_names!r}

print(
    "Generated conductor object count:",
    len(generated_objects)
)

# Save the candidate geometry before solving.
oProject.Save()

print("Starting HFSS analysis...")

oDesign.AnalyzeAll()

print("HFSS analysis completed.")


# ---------------------------------------------------------
# Export the existing HFSS reports
# ---------------------------------------------------------

oReportSetup = oDesign.GetModule(
    "ReportSetup"
)

print("Exporting S11 report...")

oReportSetup.ExportToFile(
    {ansys_cfg.REPORT_NAME!r},
    {ansys_cfg.EXPORT_CSV!r},
    False
)

print("Exporting gain report...")

oReportSetup.ExportToFile(
    {ansys_cfg.GAIN_REPORT_NAME!r},
    {ansys_cfg.EXPORT_GAIN_CSV!r},
    False
)

print("S11 CSV:")
print({ansys_cfg.EXPORT_CSV!r})

print("Gain CSV:")
print({ansys_cfg.EXPORT_GAIN_CSV!r})


# ---------------------------------------------------------
# Write a completion marker
# ---------------------------------------------------------

with open(
    {ansys_cfg.DONE_FILE!r},
    "w"
) as completion_file:
    completion_file.write(
        "HFSS simulation and CSV export completed."
    )

oProject.Save()

print("Automatic candidate simulation completed.")

oDesktop.QuitApplication()
'''

def _force_fixed_metal(
    grid: np.ndarray,
    side: str,
    config=base_cfg,
) -> None:
    """
    Reapply the fixed metal border and fixed metal regions
    after repair.
    """

    if side == "top":
        border = int(
            getattr(
                config,
                "TOP_FIXED_BORDER_CELLS",
                0,
            )
        )

        fixed_rectangles = tuple(
            getattr(
                config,
                "TOP_FIXED_METAL_RECTS",
                (),
            )
        )

    elif side == "bottom":
        border = int(
            getattr(
                config,
                "BOTTOM_FIXED_BORDER_CELLS",
                0,
            )
        )

        fixed_rectangles = tuple(
            getattr(
                config,
                "BOTTOM_FIXED_METAL_RECTS",
                (),
            )
        )

    else:
        raise ValueError(
            "side must be 'top' or 'bottom'."
        )

    rows, columns = grid.shape

    if border < 0:
        raise ValueError(
            "Fixed border cannot be negative."
        )

    if border > 0:
        if 2 * border >= min(rows, columns):
            raise ValueError(
                f"{side} fixed border is too large "
                f"for grid shape {grid.shape}."
            )

        grid[:border, :] = 1
        grid[-border:, :] = 1
        grid[:, :border] = 1
        grid[:, -border:] = 1

    for rectangle in fixed_rectangles:
        if len(rectangle) != 4:
            raise ValueError(
                "Each fixed metal rectangle must contain "
                "(row_start, row_stop, "
                "column_start, column_stop)."
            )

        row_start, row_stop, col_start, col_stop = (
            map(int, rectangle)
        )

        if not (
            0 <= row_start < row_stop <= rows
            and
            0 <= col_start < col_stop <= columns
        ):
            raise ValueError(
                f"Invalid {side} fixed rectangle: "
                f"{rectangle}"
            )

        grid[
            row_start:row_stop,
            col_start:col_stop,
        ] = 1

def _prepare_grid_for_export(
    grid: np.ndarray,
    side: str,
    config=base_cfg,
) -> np.ndarray:
    """
    Repair and validate a grid before it is converted into
    HFSS geometry.
    """

    prepared = np.asarray(
        grid,
        dtype=np.uint8,
    ).copy()

    _force_fixed_metal(
        prepared,
        side,
        config,
    )

    before = validate_waffle_grid(
        prepared.astype(int).tolist(),
        require_single_component=True,
    )

    print()
    print(f"{side.upper()} grid before repair:")
    print("  Valid:", before["is_valid"])
    print(
        "  Isolated cells:",
        len(before["isolated_cells"]),
    )
    print(
        "  Diagonal touches:",
        len(before["diagonal_touches"]),
    )
    print(
        "  Metal components:",
        before["num_metal_components"],
    )

    repair_enabled = bool(
        getattr(
            config,
            "REPAIR_BEFORE_EXPORT",
            True,
        )
    )

    if not repair_enabled:
        if not before["is_valid"]:
            raise ValueError(
                f"The {side} grid is illegal, but "
                "REPAIR_BEFORE_EXPORT is False. "
                f"Errors: {before['errors']}"
            )

        return prepared.astype(bool)

    min_island_area = int(
        getattr(
            config,
            "REPAIR_MIN_ISLAND_AREA",
            2,
        )
    )

    min_lake_area = int(
        getattr(
            config,
            "REPAIR_MIN_LAKE_AREA",
            1,
        )
    )

    max_passes = int(
        getattr(
            config,
            "REPAIR_MAX_PASSES",
            5,
        )
    )

    verbose = bool(
        getattr(
            config,
            "REPAIR_VERBOSE",
            False,
        )
    )

    validation = before

    for repair_pass in range(
        1,
        max_passes + 1,
    ):
        prepared = repair_mask(
            prepared,
            min_island_area=min_island_area,
            min_lake_area=min_lake_area,
            verbose=verbose,
        )

        prepared = np.asarray(
            prepared,
            dtype=np.uint8,
        )

        # Repair is allowed to alter cells, so force the
        # required feed border and contact areas back on.
        _force_fixed_metal(
            prepared,
            side,
            config,
        )

        validation = validate_waffle_grid(
            prepared.astype(int).tolist(),
            require_single_component=True,
        )

        print(
            f"{side.upper()} repair pass "
            f"{repair_pass}: "
            f"valid={validation['is_valid']}, "
            f"isolated="
            f"{len(validation['isolated_cells'])}, "
            f"diagonals="
            f"{len(validation['diagonal_touches'])}, "
            f"components="
            f"{validation['num_metal_components']}"
        )

        if validation["is_valid"]:
            break

    if not validation["is_valid"]:
        raise ValueError(
            f"The {side} grid is still illegal after "
            f"{max_passes} repair passes. "
            f"Errors: {validation['errors']}"
        )

    print(
        f"{side.upper()} grid passed final validation."
    )

    return prepared.astype(bool)

def build_unite_script(
    object_names,
    side_name: str,
) -> str:
    """
    Generate HFSS commands that unite all touching rectangle
    sheets on one side into one final sheet object.
    """

    object_names = [
        str(name)
        for name in object_names
        if str(name).strip()
    ]

    if len(object_names) <= 1:
        return (
            f"\n# No {side_name} unite operation needed.\n"
        )

    return f'''
# ---------------------------------------------------------
# Unite generated {side_name} rectangles
# ---------------------------------------------------------

objects_to_unite = {object_names!r}

print(
    "Uniting",
    len(objects_to_unite),
    "{side_name} rectangles."
)

try:
    oEditor.Unite(
        [
            "NAME:Selections",
            "Selections:=",
            ",".join(objects_to_unite),
        ],
        [
            "NAME:UniteParameters",
            "KeepOriginals:=",
            False,
        ]
    )

    print(
        "United {side_name} conductor object:",
        objects_to_unite[0],
    )

except Exception as unite_error:
    raise Exception(
        "Could not unite the generated {side_name} "
        "rectangles. This normally means the repaired "
        "grid is still disconnected. "
        + str(unite_error)
    )
'''

def build_planar_wgs_script(
    design: PlanarWGSDesign,
    config=base_cfg,
    unit: str = "mm",
) -> str:
    """
    Build the complete standalone HFSS script for one
    planar WGS candidate.
    """

    # -----------------------------------------------------
    # 1. Read configuration values
    # -----------------------------------------------------

    prefix = _safe_name(
        getattr(
            config,
            "GENERATED_OBJECT_PREFIX",
            "WGS_CURRENT",
        )
    )

    material = str(
        getattr(
            config,
            "WAFFLE_MATERIAL",
            "copper",
        )
    )

    transparency = float(
        getattr(
            config,
            "WAFFLE_TRANSPARENCY",
            0.0,
        )
    )

    top_color = str(
        getattr(
            config,
            "WAFFLE_COLOR_TOP",
            "(255 128 0)",
        )
    )

    bottom_color = str(
        getattr(
            config,
            "WAFFLE_COLOR_BOTTOM",
            "(255 210 0)",
        )
    )

    # -----------------------------------------------------
    # 2. Decide which grids should be exported
    # -----------------------------------------------------

    export_top = bool(
        getattr(
            config,
            "EXPORT_TOP_GRID",
            True,
        )
    )

    export_bottom = bool(
        getattr(
            config,
            "EXPORT_BOTTOM_GRID",
            True,
        )
    )

    # -----------------------------------------------------
    # Repair and convert the selected grids
    # -----------------------------------------------------

    if export_top:
        repaired_top_grid = _prepare_grid_for_export(
            design.top_grid,
            "top",
            config,
        )

        top_rects = grid_to_rectangles(
            repaired_top_grid
        )

    else:
        repaired_top_grid = None
        top_rects = []

    if export_bottom:
        repaired_bottom_grid = _prepare_grid_for_export(
            design.bottom_grid,
            "bottom",
            config,
        )

        bottom_rects = grid_to_rectangles(
            repaired_bottom_grid
        )

    else:
        repaired_bottom_grid = None
        bottom_rects = []

    # -----------------------------------------------------
    # 3. Prepare command and object-name lists
    # -----------------------------------------------------

    commands: List[str] = []
    generated_object_names: List[str] = []
    top_object_names: List[str] = []
    bottom_object_names: List[str] = []

    # -----------------------------------------------------
    # 4. Create top rectangle commands
    # -----------------------------------------------------

    for index, rect in enumerate(top_rects):
        object_name = (
            f"{prefix}_TOP_{index:05d}"
        )

        generated_object_names.append(
            object_name
        )

        top_object_names.append(
            object_name
        )

        points = rectangle_points(
            design,
            rect,
            "top",
            config,
        )

        commands.append(
            _polyline_sheet(
                object_name,
                points,
                material,
                top_color,
                transparency,
                unit,
            )
        )

    # -----------------------------------------------------
    # 5. Create bottom rectangle commands
    # -----------------------------------------------------

    for index, rect in enumerate(bottom_rects):
        object_name = (
            f"{prefix}_BOTTOM_{index:05d}"
        )

        generated_object_names.append(
            object_name
        )

        bottom_object_names.append(
            object_name
        )
        
        points = rectangle_points(
            design,
            rect,
            "bottom",
            config,
        )

        commands.append(
            _polyline_sheet(
                object_name,
                points,
                material,
                bottom_color,
                transparency,
                unit,
            )
        )

    if not commands:
        raise ValueError(
            "The design has no conductive cells to export. "
            "Check EXPORT_TOP_GRID, EXPORT_BOTTOM_GRID, "
            "and the top and bottom grid contents."
        )

    # -----------------------------------------------------
    # 6. Assemble the standalone HFSS script
    # -----------------------------------------------------

    script = _script_header()

    # Delete objects from the previous candidate.
    script += _delete_prefix_block(
        prefix
    )

    # -----------------------------------------------------
    # 7. Optionally delete the original solid conductors
    # -----------------------------------------------------

    delete_templates = bool(
        getattr(
            config,
            "DELETE_TEMPLATE_CONDUCTORS",
            False,
        )
    )

    if delete_templates:
        top_template_names = tuple(
            getattr(
                config,
                "TOP_TEMPLATE_CONDUCTOR_OBJECTS",
                (),
            )
        )

        bottom_template_names = tuple(
            getattr(
                config,
                "BOTTOM_TEMPLATE_CONDUCTOR_OBJECTS",
                (),
            )
        )

        template_names = (
            top_template_names
            + bottom_template_names
        )

        if not template_names:
            raise ValueError(
                "DELETE_TEMPLATE_CONDUCTORS=True, "
                "but no template conductor object names "
                "are configured."
            )

        script += _delete_named_objects_block(
            template_names
        )

    else:
        script += (
            "\n"
            "# Template conductors were left in place "
            "for visual placement testing.\n"
        )

    # -----------------------------------------------------
    # 8. Add the rectangle-creation commands
    # -----------------------------------------------------

    script += (
        "\n"
        "# Create "
        f"{len(top_rects)} top rectangles and "
        f"{len(bottom_rects)} bottom rectangles.\n"
    )

    script += "\n\n".join(
        commands
    )

    script += "\n\n"

    unite_rectangles = bool(
        getattr(
            config,
            "UNITE_GENERATED_RECTANGLES",
            True,
        )
    )

    if unite_rectangles:
        script += build_unite_script(
            top_object_names,
            "top",
        )

        script += build_unite_script(
            bottom_object_names,
            "bottom",
        )

        script += "\n\n"

    # -----------------------------------------------------
    # 9. Assign Perfect E after objects are created
    # -----------------------------------------------------

    script += build_perfect_e_script(
        prefix,
        config,
    )

    script += "\n\n"

        # -----------------------------------------------------
    # 10. Optional automatic simulation and CSV export
    # -----------------------------------------------------

    automate_simulation = bool(
        getattr(
            config,
            "AUTOMATE_SIMULATION",
            False,
        )
    )

    if automate_simulation:
        script += build_automation_tail(
            generated_object_names
        )

        script += "\n\n"

    else:
        # -------------------------------------------------
        # 11. Optional project save when automation is off
        # -------------------------------------------------

        save_project = bool(
            getattr(
                config,
                "SAVE_PROJECT_AFTER_GEOMETRY",
                False,
            )
        )

        if save_project:
            script += "oProject.Save()\n"
        else:
            script += (
                "# Project save disabled while testing.\n"
            )

        # -------------------------------------------------
        # 12. Optional ANSYS close when automation is off
        # -------------------------------------------------

        close_ansys = bool(
            getattr(
                config,
                "CLOSE_ANSYS_AFTER_GEOMETRY",
                False,
            )
        )

        if close_ansys:
            script += (
                "oDesktop.QuitApplication()\n"
            )
        else:
            script += (
                "# ANSYS close disabled.\n"
            )

    return script

def write_planar_wgs_script(
    design: PlanarWGSDesign,
    script_path: str = "current_candidate.py",
    config=base_cfg,
) -> str:
    """
    Build a standalone HFSS script and write it to disk.

    Returns the absolute path of the generated script.
    """

    script_path = os.path.abspath(
        script_path
    )

    output_folder = os.path.dirname(
        script_path
    )

    if output_folder:
        os.makedirs(
            output_folder,
            exist_ok=True,
        )

    script_text = build_planar_wgs_script(
        design,
        config=config,
    )

    with open(
        script_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            script_text
        )

    return script_path