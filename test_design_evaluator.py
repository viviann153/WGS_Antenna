from ansys_s11_bridge import read_s11_csv
from design_evaluator import score_design

csv_path = r"C:\Users\rikhi\Desktop\s11_export.csv"

result = read_s11_csv(csv_path)

score, stats = score_design(result.frequency, result.s11)

print("Score:", score)
print("Stats:")
for key, value in stats.items():
    print(key, ":", value)