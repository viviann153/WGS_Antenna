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

ANSYS_EXE = r"C:\Program Files\ANSYS Inc\v252\AnsysEM\ansysedt.exe"

PROJECT_PATH = r"C:\Users\vivix\OneDrive\Documents\Stuff\Project1.aedt"
PROJECT_NAME = "Project1"
DESIGN_NAME = "HFSSDesign1"

REPORT_NAME = "S Parameter Plot1"

PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(PROJECT_FOLDER, "ansys_output")
EXPORT_CSV = r"C:\Users\vivix\OneDrive\Documents\Stuff\s11_export.csv"
GENERATED_HFSS_SCRIPT = os.path.join(EXPORT_DIR, "generated_export_s11.py")


# -----------------------------------------------------------------------------
# 4) Run options
# -----------------------------------------------------------------------------
# True  -> run oDesign.AnalyzeAll() before exporting.
# False -> only export an existing solved report.
ANALYZE_BEFORE_EXPORT = True

# Save the project after the run/export.
SAVE_PROJECT_AFTER_RUN = True

# Close ANSYS after export.
CLOSE_ANSYS_AFTER_RUN = True

# Some ANSYS versions support non-graphical mode with -ng.
# Leave False until the normal GUI run works.
RUN_NON_GRAPHICAL = False
