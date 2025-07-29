import pickle
import numpy as np
from collections import Counter

# Load saved dataset
with open('all_windows.pkl', 'rb') as f:
    all_windows = pickle.load(f)

print(f"\nLoaded {len(all_windows)} windows")

# Log variables
window_lengths = []
activity_counter = Counter()
missing_keys_summary = []

# Define expected modalities (can modify as needed)
expected_modalities = [
    'pose_3d', 'pose_2d',
    'sw_l_acc', 'sw_l_gyr', 'sw_l_hr',
    'sw_r_acc', 'sw_r_gyr', 'sw_r_hr'
]

# Analyze each window
for i, (modalities, label) in enumerate(all_windows):
    activity_counter[label] += 1

    # Frame length check
    length = len(next(iter(modalities.values())))
    window_lengths.append(length)

    # Check missing modalities
    missing_keys = [k for k in expected_modalities if k not in modalities]
    if missing_keys:
        missing_keys_summary.append((i, label, missing_keys))

# Summary report
print("\nActivity Distribution:")
for act, count in activity_counter.items():
    print(f"  {act}: {count}")

print("\nWindow Lengths:")
print(f"  Min: {min(window_lengths)} frames")
print(f"  Max: {max(window_lengths)} frames")
print(f"  Avg: {np.mean(window_lengths):.2f} frames")

print("\nMissing Modalities:")
print(f"  {len(missing_keys_summary)} windows missing required modalities")
for i, label, missing in missing_keys_summary[:]:
    print(f"  Window #{i} ({label}): missing {missing}")

if len(missing_keys_summary) > 5:
    print("  ...and more.")