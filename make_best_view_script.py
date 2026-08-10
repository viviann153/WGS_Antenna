import os
import numpy as np

import ansys_config as ansys_cfg
import base_antenna_config as base_cfg

from optimization_controller import (
    export_design_vector_to_hfss,
)


CURRENT_FOLDER = os.path.dirname(
    os.path.abspath(__file__)
)

BEST_VECTOR_PATH = os.path.join(
    CURRENT_FOLDER,
    "best_result",
    "best_design.npy",
)

BEST_PROJECT_PATH = (
    r"C:\Users\vivix\OneDrive\Documents"
    r"\Ansoft\Project5_best.aedt"
)

BEST_SCRIPT_PATH = os.path.join(
    CURRENT_FOLDER,
    "best_result",
    "open_best_in_hfss.py",
)


if not os.path.exists(BEST_VECTOR_PATH):
    raise FileNotFoundError(
        "Best PSO vector was not found:\n"
        + BEST_VECTOR_PATH
    )

if not os.path.exists(BEST_PROJECT_PATH):
    raise FileNotFoundError(
        "Best-design HFSS project was not found:\n"
        + BEST_PROJECT_PATH
    )


# Point the generated HFSS script to the copied project.
ansys_cfg.PROJECT_PATH = BEST_PROJECT_PATH
ansys_cfg.PROJECT_NAME = "Project5_best"

# Build the geometry without solving or closing ANSYS.
base_cfg.AUTOMATE_SIMULATION = False
base_cfg.SAVE_PROJECT_AFTER_GEOMETRY = True
base_cfg.CLOSE_ANSYS_AFTER_GEOMETRY = False

best_vector = np.load(
    BEST_VECTOR_PATH
)

script_path, geometry_stats = (
    export_design_vector_to_hfss(
        best_vector,
        filename=BEST_SCRIPT_PATH,
        object_prefix="WGS_BEST",
        return_metadata=True,
    )
)

print("Best-design viewing script created:")
print(script_path)

print()
print("Geometry hash:")
print(geometry_stats["geometry_hash"])