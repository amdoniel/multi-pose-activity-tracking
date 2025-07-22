# import os
# import numpy as np
# import pandas as pd

# def load_labels(label_path):
#     df = pd.read_csv(label_path, header=None)
#     df.columns = ['start_frame', 'end_frame', 'repetitions', 'activity']
#     df['start_time'] = df['start_frame'] / 100
#     df['end_time'] = df['end_frame'] / 100
#     return df[['start_time', 'end_time', 'repetitions', 'activity']].values.tolist()

# def extract_labeled_windows(modalities, labels, fs=100):
#     data_windows = []
#     for label in labels:
#         start_time, end_time, _, activity = label
#         start_idx = int(start_time * fs)
#         end_idx = int(end_time * fs)

#         window = {}
#         for name, data in modalities.items():
#             if data is None:
#                 continue
#             try:
#                 if "pose" in name:
#                     cut = data[:, start_idx:end_idx, :].transpose(1, 0, 2).reshape(end_idx - start_idx, -1)
#                 else:
#                     cut = data[start_idx:end_idx]
#                 window[name] = cut
#             except IndexError:
#                 continue
#         data_windows.append((window, activity))
#     return data_windows

# def extract_all_windows(folder_list, base_dir='mm-fit'):
#     file_suffixes = [
#         'sw_l_acc', 'sw_l_gyr', 'sw_l_hr',
#         'sw_r_acc', 'sw_r_gyr', 'sw_r_hr',
#         'sp_l_acc', 'sp_l_gyr', 'sp_l_mag',
#         'sp_r_acc', 'sp_r_gyr', 'sp_r_mag',
#         'eb_l_acc', 'eb_l_gyr',
#         'pose_2d', 'pose_3d'
#     ]

#     all_windows = []

#     for w_id in folder_list:
#         print(f"Processing {w_id}...")
#         data_dir = os.path.join(base_dir, w_id)

#         # Load modalities
#         modalities = {}
#         for suffix in file_suffixes:
#             file_path = os.path.join(data_dir, f"{w_id}_{suffix}.npy")
#             if os.path.exists(file_path):
#                 modalities[suffix] = np.load(file_path)
#             else:
#                 modalities[suffix] = None

#         # Load labels
#         label_path = os.path.join(data_dir, f"{w_id}_labels.csv")
#         if not os.path.exists(label_path):
#             print(f"Skipping {w_id}: No label file found.")
#             continue

#         labels = load_labels(label_path)
#         windows = extract_labeled_windows(modalities, labels)
#         print(f"{len(windows)} windows extracted from {w_id}")
#         all_windows.extend(windows)

#     print(f"\nTOTAL: {len(all_windows)} training windows extracted from all folders.")
#     return all_windows


import pickle

with open('all_windows.pkl', 'rb') as f:
    loaded = pickle.load(f)
# print(loaded)  # {'a': 1, 'b': 2}
type(loaded[0])




import pickle

with open('all_windows.pkl', 'rb') as f:
    data = pickle.load(f)

type(data[1])

# import matplotlib.pyplot as plt

# # Example: plotting values from a dictionary
# import matplotlib.pyplot as plt

# if isinstance(data, dict):
#     for i, (key, value) in enumerate(data.items()):
#         plt.figure(figsize=(8, 3))
#         if isinstance(value, (list, tuple)):
#             plt.plot(value)
#         elif hasattr(value, 'shape'):  # likely NumPy array
#             if value.ndim == 1:
#                 plt.plot(value)
#             else:
#                 for j in range(value.shape[1]):
#                     plt.plot(value[:, j], label=f'Feature {j+1}')
#                 plt.legend()
#         plt.title(f"Visualization of: {key}")
#         plt.xlabel("Time or Index")
#         plt.ylabel("Value")
#         plt.tight_layout()
#         plt.show()

#         if i >= 4:  # Limit to first 5 plots
#             break


# import matplotlib.pyplot as plt

# # Pick a sample workout session
# sample = data[0]  # or loop through more

# for key, value in sample.items():
#     plt.figure(figsize=(8, 3))
#     plt.title(f"{key} in w00")
    
#     if hasattr(value, 'shape'):
#         if value.ndim == 1:
#             plt.plot(value)
#         else:
#             for i in range(min(value.shape[1], 3)):  # plot first 3 features
#                 plt.plot(value[:, i], label=f'Feature {i+1}')
#             plt.legend()
#     elif isinstance(value, (list, tuple)):
#         plt.plot(value)
#     else:
#         print(f"Cannot plot: {key} → {type(value)}")
    
#     plt.xlabel("Time or Index")
#     plt.ylabel("Value")
#     plt.tight_layout()
#     plt.show()
