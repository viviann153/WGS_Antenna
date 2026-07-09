from ansys_s11_bridge import run_ansys_export

result = run_ansys_export()

freq = result.frequency
s11 = result.s11

print("Automatic HFSS export worked!")
print("Number of points:", len(freq))
print("Frequency column:", result.frequency_column)
print("S11 column:", result.s11_column)
print("First 5 freq values:", freq[:5])
print("First 5 S11 values:", s11[:5])
print("Minimum S11:", result.min_s11_db)
print("Frequency at minimum S11:", result.min_s11_frequency)