from ansys_s11_bridge import read_s11_csv

csv_path = r"C:\Users\vivix\OneDrive\Documents\Stuff\s11_export.csv"

result = read_s11_csv(csv_path)

freq = result.frequency
s11 = result.s11

print("Frequency data:")
print(freq)

print("\nS11 data:")
print(s11)

print("\nNumber of frequency points:", len(freq))
print("Minimum S11:", result.min_s11_db)
print("Frequency at minimum S11:", result.min_s11_frequency)