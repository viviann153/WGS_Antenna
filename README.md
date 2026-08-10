## EDIT ansys_config

ANSYS_EXE = r"C:\Program Files\ANSYS Inc\v252\AnsysEM\ansysedt.exe"

PROJECT_PATH = r"C:\path\to\MyAntenna_optimizer.aedt"
PROJECT_NAME = "MyAntenna_optimizer"
DESIGN_NAME = "HFSSDesign1"

SETUP_NAME = "Setup1"

REPORT_NAME = "Terminal S Parameter Plot1"
GAIN_REPORT_NAME = "Gain Plot1"

## EDIT base_antenna_config

SUBSTRATE_LENGTH_M = ...
SUBSTRATE_WIDTH_M = ...
SUBSTRATE_THICKNESS_M = ...


# EDIT SUBSTRATE

SUBSTRATE_CENTER_M = (x, y, z)

LENGTH_AXIS = (...)
WIDTH_AXIS = (...)
NORMAL_AXIS = (...)

TOP_LENGTH_M = ...
TOP_WIDTH_M = ...
TOP_CELL_SIZE_M = ...

BOTTOM_LENGTH_M = ...
BOTTOM_WIDTH_M = ...
BOTTOM_CELL_SIZE_M = ...

# FIXED METAL

TOP_FIXED_BORDER_CELLS = 1
BOTTOM_FIXED_BORDER_CELLS = 1

Extra fixed rectangle:

BOTTOM_FIXED_METAL_RECTS = (
    (13, 17, 0, 3),
)

Format:

(row_start, row_stop, column_start, column_stop)

# HFSS CONDUCTOR NAMES

TOP_TEMPLATE_CONDUCTOR_OBJECTS = (
    "TopPatchTemplate",
)

BOTTOM_TEMPLATE_CONDUCTOR_OBJECTS = (
    "BottomGroundTemplate",
)

# TARGET

TARGET_FREQUENCY_GHZ = 2.4
TARGET_WINDOW_GHZ = 0.10

# WEIGTHS

S11_SCORE_WEIGHT = 0.33
GAIN_SCORE_WEIGHT = 0.28
ALIGNMENT_SCORE_WEIGHT = 0.17
TARGET_FREQUENCY_SCORE_WEIGHT = 0.22
TRANSPARENCY_SCORE_WEIGHT = 0.0

## EDIT csv_optimizer

N_PARTICLES = 10
N_GENERATIONS = 6
RANDOM_SEED = 6

## TO: 
- throw away the current swarm state,

- start again at Generation 0 / Particle 0

:

ARCHIVE CURRENT RUN:
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$folder = ".\archive\run_$stamp"

New-Item -ItemType Directory -Path $folder -Force | Out-Null

$items = @(
    "optimizer_state.pkl",
    "geometry_cache.json",
    "optimization_history.jsonl",
    "best_result",
    "candidate_results",
    "candidates"
)

foreach ($item in $items) {
    if (Test-Path $item) {
        Move-Item $item $folder
    }
}

TO CLEANUP TEMP OUTPUT:
Remove-Item .\ansys_output\s11_export.csv -ErrorAction SilentlyContinue
Remove-Item .\ansys_output\gain_export.csv -ErrorAction SilentlyContinue
Remove-Item .\ansys_output\hfss_complete.txt -ErrorAction SilentlyContinue
Remove-Item .\ansys_output\hfss_error.txt -ErrorAction SilentlyContinue
Remove-Item .\ansys_output\automation_log.txt -ErrorAction SilentlyContinue
