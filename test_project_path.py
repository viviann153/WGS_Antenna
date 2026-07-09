import os
import ansys_config as cfg

print("PROJECT_PATH:", cfg.PROJECT_PATH)
print("Project exists:", os.path.exists(cfg.PROJECT_PATH))
print("Folder exists:", os.path.exists(os.path.dirname(cfg.PROJECT_PATH)))