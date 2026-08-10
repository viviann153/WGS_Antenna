"""
Tells Python where ANSYS is installed, which HFSS project to open, and 
where simulation results should be written.
"""

from __future__ import annotations

import os

ANSYS_EXE = r"C:\Program Files\ANSYS Inc\v252\AnsysEM\ansysedt.exe"

PROJECT_PATH = r"C:\Users\vivix\OneDrive\Documents\Ansoft\Project5.aedt"
PROJECT_NAME = "Project5"
DESIGN_NAME = "HFSSDesign1"

SETUP_NAME = "Setup1"

REPORT_NAME = "Terminal S Parameter Plot1"
GAIN_REPORT_NAME = "Gain Plot1"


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

# True  -> run oDesign.AnalyzeAll() before exporting.
# False -> only export an existing solved report.
ANALYZE_BEFORE_EXPORT = True

# Save the project after the run/export.
SAVE_PROJECT_AFTER_RUN = True

# Close ANSYS after export.
CLOSE_ANSYS_AFTER_RUN = False

RUN_NON_GRAPHICAL = False
