import pickle
from data_preparation import extract_all_windows

# List of MM-Fit folders to include
all_ids = ['w00', 'w01', 'w02', 'w03', 'w04']

# Extract labeled windows using your new function
all_windows = extract_all_windows(all_ids)

# Save the extracted training data to disk
output_path = 'all_windows.pkl'
with open(output_path, 'wb') as f:
    pickle.dump(all_windows, f)

print(f"\nSaved training dataset to {output_path}")