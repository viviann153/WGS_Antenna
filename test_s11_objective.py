from ansys_s11_bridge import read_s11_csv, objective_from_s11

csv_path = r"C:\Users\vivix\OneDrive\Documents\Stuff\s11_export.csv"

result = read_s11_csv(csv_path)
score = objective_from_s11(result)

print("Frequency points:", len(result.frequency))
print("Minimum S11:", result.min_s11_db)
print("Frequency at min S11:", result.min_s11_frequency)
print("Optimizer score:", score)