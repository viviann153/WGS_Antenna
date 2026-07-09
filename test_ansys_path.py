import os
import ansys_config as cfg

print(cfg.ANSYS_EXE)
print("Exists:", os.path.exists(cfg.ANSYS_EXE))