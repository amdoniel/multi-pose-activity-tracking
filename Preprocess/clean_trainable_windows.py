import pickle
import numpy as np

required_modalities = [
    'pose_3d',
    'sw_l_acc', 'sw_l_gyr', 'sw_l_hr',
    'sw_r_acc', 'sw_r_gyr', 'sw_r_hr'
]

with open('all_windows_filtered.pkl', 'rb') as f:
    all_windows = pickle.load(f)

clean_windows = []
bad_indices = []

for idx, (modalities, label) in enumerate(all_windows):
    try:
        # Check if all required modalities exist
        if not all(k in modalities for k in required_modalities):
            raise ValueError("Missing modality key")

        time_lengths = []

        for k in required_modalities:
            arr = modalities[k]
            if arr.ndim == 1:
                arr = np.expand_dims(arr, axis=1)  # Expand heart rate to shape [T, 1]

            if arr.shape[0] == 0:
                raise ValueError(f"{k} is empty")

            time_lengths.append(arr.shape[0])

        # Ensure all modalities have the same time length
        if len(set(time_lengths)) != 1:
            raise ValueError("Inconsistent frame lengths")

        clean_windows.append((modalities, label))

    except Exception as e:
        print(f"Sample {idx} dropped: {e}")
        bad_indices.append(idx)

print(f"\nOriginal: {len(all_windows)}")
print(f"Removed : {len(bad_indices)}")
print(f"Retained: {len(clean_windows)}")

with open('all_windows_trainable.pkl', 'wb') as f:
    pickle.dump(clean_windows, f)

print("Saved clean dataset to all_windows_trainable.pkl")