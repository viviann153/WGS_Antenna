"""Configuration for applying a double-sided planar waffle grid to an HFSS base antenna.

The Plexiglas substrate, feed, ports, radiation region, reports, and solution setup
remain in the existing HFSS project. Python replaces only the conductive sheets
listed in TOP_TEMPLATE_CONDUCTOR_OBJECTS and BOTTOM_TEMPLATE_CONDUCTOR_OBJECTS.

All lengths are in meters.
"""

# -----------------------------------------------------------------------------
# Base substrate geometry
# -----------------------------------------------------------------------------
# Replace None with the measured substrate dimensions from HFSS.
SUBSTRATE_LENGTH_M = 70e-3      # local +X direction
SUBSTRATE_WIDTH_M = 60e-3       # local +Y direction
SUBSTRATE_THICKNESS_M = 1.6e-3   # local +Z / surface-normal direction

# Center of the Plexiglas substrate in the HFSS Global coordinate system.
SUBSTRATE_CENTER_M = (0.0, 0.0, 0.8e-3)

# Unit directions of the substrate's local axes in HFSS Global coordinates.
# These defaults are correct when the substrate is aligned to Global X/Y/Z.
LENGTH_AXIS = (1.0, 0.0, 0.0)
WIDTH_AXIS = (0.0, 1.0, 0.0)
NORMAL_AXIS = (0.0, 0.0, 1.0)

# Small separation from the substrate surfaces to avoid coincident geometry.
# Start with zero. Use about 1e-6 only if HFSS reports coincident-face errors.
SURFACE_OFFSET_M = 0.0

# ---------------------------------------------------------
# Top patch optimization region
# ---------------------------------------------------------

TOP_LENGTH_M = 38e-3
TOP_WIDTH_M = 46e-3
TOP_CELL_SIZE_M = 2e-3

TOP_FIXED_BORDER_CELLS = 1

TOP_FIXED_METAL_RECTS = (
    # Add a feed-contact area here when needed.
)

# ---------------------------------------------------------
# Bottom-ground optimization region
# ---------------------------------------------------------

BOTTOM_LENGTH_M = 70e-3
BOTTOM_WIDTH_M = 60e-3
BOTTOM_CELL_SIZE_M = 2e-3

BOTTOM_FIXED_BORDER_CELLS = 1

BOTTOM_FIXED_METAL_RECTS = (
    # Preserve metal around the lumped-port reference.
    (13, 17, 0, 3),
)


# ---------------------------------------------------------
# Optimize and export both
# ---------------------------------------------------------

OPTIMIZE_TOP = True
OPTIMIZE_BOTTOM = True

EXPORT_TOP_GRID = True
EXPORT_BOTTOM_GRID = True

# -----------------------------------------------------------------------------
# Waffle-grid controls
# -----------------------------------------------------------------------------
CELL_SIZE_M = 2.0e-3
THRESHOLD = 0.5

# A fixed metal border helps keep each layer connected. Set to 0 when unwanted.
TOP_FIXED_BORDER_CELLS = 1
BOTTOM_FIXED_BORDER_CELLS = 1

# Additional always-metal rectangles in grid indexes.
# Each tuple is (row_start, row_stop, col_start, col_stop), stop-exclusive.
# Use these for feed/contact regions that must never be removed.
TOP_FIXED_METAL_RECTS = ()
BOTTOM_FIXED_METAL_RECTS = (
    (13, 17, 0, 3),
)

# If a side is not optimized, True keeps it as a solid conductive layer.
TOP_DEFAULT_METAL = True
BOTTOM_DEFAULT_METAL = True

# Repair checkerboards, islands, and disconnected components before export.
REPAIR_BEFORE_EXPORT = True

REPAIR_VERBOSE= True


UNITE_GENERATED_RECTANGLES = True

EXTRA_GENERATED_CLEANUP_PATTERNS = (
    "WGS_SOLID_TEST*",
    "WGS_DUAL_TEST*",
    "WGS_DUAL_PATTERN*",
)

# ---------------------------------------------------------
# Optimization target
# ---------------------------------------------------------

TARGET_FREQUENCY_GHZ = 2.4

# Half-width around the target frequency.
# 0.10 means evaluate roughly 2.30–2.50 GHz.
TARGET_WINDOW_GHZ = 0.10


# ---------------------------------------------------------
# Objective-function weights
# Must add to 1.0
# ---------------------------------------------------------

S11_SCORE_WEIGHT = 0.33
GAIN_SCORE_WEIGHT = 0.28
ALIGNMENT_SCORE_WEIGHT = 0.17
TARGET_FREQUENCY_SCORE_WEIGHT = 0.22
TRANSPARENCY_SCORE_WEIGHT = 0.0

# ---------------------------------------------------------
# RF component scoring ranges
# ---------------------------------------------------------

# S11 receives 0 points at -5 dB or worse and
# 10 points at -20 dB or better.
S11_BAD_DB = -5.0
S11_GOOD_DB = -20.0

# Gain receives 0 points at -25 dBi or worse and
# 10 points at 0 dBi or better.
GAIN_BAD_DB = -25.0
GAIN_GOOD_DB = 0.0

# Frequency difference allowed between best S11 and
# best gain before the alignment score drops sharply.
ALIGNMENT_TOLERANCE_GHZ = 0.05

# ---------------------------------------------------------
# Geometry repair penalty
# ---------------------------------------------------------

REPAIR_PENALTY_SCALE = 5.0

REPAIR_MIN_ISLAND_AREA = 4
REPAIR_MIN_LAKE_AREA = 2
REPAIR_MAX_PASSES = 5


# ---------------------------------------------------------
# Binary PSO settings
# ---------------------------------------------------------

PSO_INERTIA_START = 0.90
PSO_INERTIA_END = 0.40
PSO_COGNITIVE = 1.50
PSO_SOCIAL = 1.50
PSO_VELOCITY_LIMIT = 4.0


# ---------------------------------------------------------
# HFSS failure handling
# ---------------------------------------------------------

MAX_HFSS_RETRIES = 1
FAILED_OPTIMIZER_SCORE = 1.0e6


# Change this whenever the scoring formula changes.
SCORE_VERSION = "binary_pso_target_transparency_v4"
# -----------------------------------------------------------------------------
# HFSS object handling
# -----------------------------------------------------------------------------
# IMPORTANT: Enter only the names of the full conductive layer objects that the
# waffle grid replaces. Do not include the feed, port sheet, substrate, or other
# fixed antenna objects unless they are intentionally being replaced.
TOP_TEMPLATE_CONDUCTOR_OBJECTS = (
    "TopPatchTemplate",
)

BOTTOM_TEMPLATE_CONDUCTOR_OBJECTS = (
    "BottomGroundTemplate",
)

# The continuous template layers must be removed, or they electrically fill the
# waffle holes. Keep False for the first visual placement test. Change to True
# only after the names above are correct and you are working from a backup copy.
DELETE_TEMPLATE_CONDUCTORS = True

GENERATED_OBJECT_PREFIX = "WGS_CURRENT"
WAFFLE_MATERIAL = "copper"  # Change to your actual conductor material.
WAFFLE_COLOR_TOP = "(255 128 0)"
WAFFLE_COLOR_BOTTOM = "(255 210 0)"
WAFFLE_TRANSPARENCY = 0.35

# ---------------------------------------------------------
# Generated conductor boundary
# ---------------------------------------------------------

AUTO_ASSIGN_PERFECT_E = True

PERFECT_E_BOUNDARY_NAME = (
    "WGS_Generated_PerfectE"
)

# False: create geometry and stop for visual inspection.
# True: create geometry, simulate, and export CSV files.
AUTOMATE_SIMULATION = True

# Protect the base template while positioning the grid.
SAVE_PROJECT_AFTER_GEOMETRY = False
CLOSE_ANSYS_AFTER_GEOMETRY = False
