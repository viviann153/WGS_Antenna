"""
ansys_config.py

Edit this file for your ANSYS / HFSS installation and project.
Place this file in the same folder as your current project files:
    connected_validator.py
    main.py
    validator_updated_only.py
    WGS_pixels.py

The companion file `ansys_s11_bridge.py` reads these settings.
"""

from __future__ import annotations

import os


# -----------------------------------------------------------------------------
# 1) ANSYS Electronics Desktop executable
# -----------------------------------------------------------------------------
# Common examples:
#   Student version:
#       r"C:\Program Files\AnsysEM\Ansys Student\v222\Win64\ansysedtsv.exe"
#   Full version:
#       r"C:\Program Files\AnsysEM\v241\Win64\ansysedt.exe"
ANSYS_EXE = r"C:\Program Files\ANSYS Inc\v252\AnsysEM\ansysedt.exe"

# -----------------------------------------------------------------------------
# 2) HFSS project/design/report names
# -----------------------------------------------------------------------------
# Change these to match your .aedt project.
PROJECT_PATH = r"C:\Users\vivix\OneDrive\Documents\Ansoft\Project5.aedt"
PROJECT_NAME = "Project5"
DESIGN_NAME = "HFSSDesign1"

SETUP_NAME = "Setup1"

# This report must already exist in HFSS.
# Example report names are often things like:
#   "Terminal S Parameter Plot 1"
#   "S Parameter Plot 1"
REPORT_NAME = "Terminal S Parameter Plot1"
GAIN_REPORT_NAME = "Gain Plot1"

# -----------------------------------------------------------------------------
# 3) Output locations
# -----------------------------------------------------------------------------
# By default, exported CSV/scripts go into a local `ansys_output` folder next to
# your Python files. You may replace this with any Windows path.
PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(PROJECT_FOLDER, "ansys_output")

EXPORT_CSV = os.path.join(
    EXPORT_DIR,
    "s11_export.csv",
)

EXPORT_GAIN_CSV = os.path.join(
    EXPORT_DIR,
    "gain_export.csv",
)

DONE_FILE = os.path.join(
    EXPORT_DIR,
    "hfss_complete.txt",
)


# -----------------------------------------------------------------------------
# 4) Run options
# -----------------------------------------------------------------------------
# True  -> run oDesign.AnalyzeAll() before exporting.
# False -> only export an existing solved report.
ANALYZE_BEFORE_EXPORT = True

# Save the project after the run/export.
SAVE_PROJECT_AFTER_RUN = True

# Close ANSYS after export.
CLOSE_ANSYS_AFTER_RUN = False

# Some ANSYS versions support non-graphical mode with -ng.
# Leave False until the normal GUI run works.
RUN_NON_GRAPHICAL = False
