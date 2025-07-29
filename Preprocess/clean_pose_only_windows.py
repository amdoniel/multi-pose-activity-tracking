import pickle
import numpy as np

# Load the filtered dataset
with open('all_windows_filtered.pkl', 'rb') as f:
    all_windows = pickle.load(f)

cleaned = []
dropped = []

for idx, (modalities, label) in enumerate(all_windows):
    pose = modalities.get('pose_3d')

    try:
        if pose is None:
            raise ValueError("Missing pose_3d")
        if not isinstance(pose, np.ndarray):
            raise ValueError("Not a numpy array")
        if pose.ndim != 2:
            raise ValueError(f"Wrong shape: {pose.shape}")
        if pose.shape[0] == 0 or pose.shape[1] == 0:
            raise ValueError(f"Empty tensor: {pose.shape}")

        cleaned.append((modalities, label))

    except Exception as e:
        print(f"Dropping sample {idx}: {e}")
        dropped.append(idx)

# Save clean file
with open('all_windows_pose_cleaned.pkl', 'wb') as f:
    pickle.dump(cleaned, f)

print(f"\nSaved {len(cleaned)} clean pose-only samples.")
print(f"Dropped {len(dropped)} broken samples.")