import os
import numpy as np
import pandas as pd

# Define folders you want to process
all_ids = ['w00', 'w01', 'w02', 'w03', 'w04']
base_dir = 'mm-fit'

# The file types (modalities) to extract
file_suffixes = [
    # 'sw_l_acc', 'sw_l_gyr', 'sw_l_hr',
    # 'sw_r_acc', 'sw_r_gyr', 'sw_r_hr',
    # 'sp_r_acc', 'sp_r_gyr', 'sp_r_mag',
    # 'eb_l_acc', 'eb_l_gyr',
    # 'pose_2d', 'pose_3d'

    'sw_l_acc', 'sw_l_gyr', 'sw_l_hr',
    'sw_r_acc', 'sw_r_gyr', 'sw_r_hr',
    'sp_l_acc', 'sp_l_gyr', 'sp_l_mag',
    'sp_r_acc', 'sp_r_gyr', 'sp_r_mag',
    'eb_l_acc', 'eb_l_gyr',
    'pose_2d', 'pose_3d'
]

# Step 1: Define label + window extraction logic
def load_labels(label_path):
    df = pd.read_csv(label_path, header=None)
    df.columns = ['start_frame', 'end_frame', 'repetitions', 'activity']
    df['start_time'] = df['start_frame'] / 100
    df['end_time'] = df['end_frame'] / 100
    return df[['start_time', 'end_time', 'repetitions', 'activity']].values.tolist()

def extract_labeled_windows(modalities, labels, fs=100):
    data_windows = []
    for label in labels:
        start_time, end_time, _, activity = label
        start_idx = int(start_time * fs)
        end_idx = int(end_time * fs)

        window = {}
        for name, data in modalities.items():
            if data is None:
                continue
            try:
                if "pose" in name:
                    cut = data[:, start_idx:end_idx, :].transpose(1, 0, 2).reshape(end_idx - start_idx, -1)
                else:
                    cut = data[start_idx:end_idx]
                window[name] = cut
            except IndexError:
                continue
        data_windows.append((window, activity))
    return data_windows

# Step 2: Loop through all folders
all_windows = []

for w_id in all_ids:
    print(f"Processing {w_id}...")
    data_dir = os.path.join(base_dir, w_id)

    # Load modalities
    modalities = {}
    for suffix in file_suffixes:
        file_path = os.path.join(data_dir, f"{w_id}_{suffix}.npy")
        if os.path.exists(file_path):
            modalities[suffix] = np.load(file_path)
        else:
            modalities[suffix] = None

    # Load labels
    label_path = os.path.join(data_dir, f"{w_id}_labels.csv")
    if not os.path.exists(label_path):
        print(f"Skipping {w_id}: No label file found.")
        continue
    labels = load_labels(label_path)

    # Extract windows for this session
    windows = extract_labeled_windows(modalities, labels)
    print(f" {len(windows)} windows extracted from {w_id}")
    all_windows.extend(windows)

# Step 3: Final report
print(f"\n TOTAL: {len(all_windows)} training windows extracted from all sessions.")