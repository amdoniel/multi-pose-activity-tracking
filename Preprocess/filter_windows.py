import pickle

with open('all_windows.pkl', 'rb') as f:
    all_windows = pickle.load(f)

expected_modalities = [
    'pose_3d', 'pose_2d',
    'sw_l_acc', 'sw_l_gyr', 'sw_l_hr',
    'sw_r_acc', 'sw_r_gyr', 'sw_r_hr'
]

filtered_windows = [
    (modalities, label)
    for modalities, label in all_windows
    if all(k in modalities for k in expected_modalities)
]

print(f"Retained {len(filtered_windows)} of {len(all_windows)} windows after filtering.")

# Save cleaned dataset
with open('all_windows_filtered.pkl', 'wb') as f:
    pickle.dump(filtered_windows, f)

print("Saved cleaned dataset to all_windows_filtered.pkl")