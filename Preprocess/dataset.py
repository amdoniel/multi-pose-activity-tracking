# import pickle
# import torch
# from torch.utils.data import Dataset
# import numpy as np

# class MMFitDataset(Dataset):
#     def __init__(self, pkl_path, label_to_idx=None):
#         with open(pkl_path, 'rb') as f:
#             self.data = pickle.load(f)

#         self.label_to_idx = label_to_idx or self._build_label_map()

#     def _build_label_map(self):
#         unique_labels = sorted(set(label for _, label in self.data))
#         return {label: idx for idx, label in enumerate(unique_labels)}

#     def __len__(self):
#         return len(self.data)

#     # def __getitem__(self, idx):
#     #     modalities, label = self.data[idx]

#     #     # Pose input: shape [T, J*3] → e.g., [300, 54]
#     #     pose_tensor = torch.tensor(modalities['pose_3d'], dtype=torch.float32)

#     #     # Sensor input: concatenate relevant sensor features along last axis
#     #     sensor_keys = [
#     #         'sw_l_acc', 'sw_l_gyr', 'sw_l_hr',
#     #         'sw_r_acc', 'sw_r_gyr', 'sw_r_hr'
#     #     ]

#     #     sensor_streams = []
#     #     for key in sensor_keys:
#     #         if modalities[key].ndim == 1:  # heart rate
#     #             stream = np.expand_dims(modalities[key], axis=1)
#     #         else:
#     #             stream = modalities[key]
#     #         sensor_streams.append(stream)

#     #     # Stack sensor features along last dimension
#     #     sensor_array = np.concatenate(sensor_streams, axis=1)  # shape: [T, features]
#     #     sensor_tensor = torch.tensor(sensor_array, dtype=torch.float32)

#     #     # Output label as index
#     #     label_idx = self.label_to_idx[label]
#     #     label_tensor = torch.tensor(label_idx, dtype=torch.long)

#     #     return pose_tensor, sensor_tensor, label_tensor


#     def __getitem__(self, idx):
#         modalities, label = self.data[idx]

#         pose_tensor = torch.tensor(modalities['pose_3d'], dtype=torch.float32)

#         sensor_keys = [
#             'sw_l_acc', 'sw_l_gyr', 'sw_l_hr',
#             'sw_r_acc', 'sw_r_gyr', 'sw_r_hr'
#         ]

#         sensor_streams = []
#         time_len = None

#         for key in sensor_keys:
#             stream = modalities[key]
#             if stream.ndim == 1:
#                 stream = np.expand_dims(stream, axis=1)

#             if stream.shape[0] == 0:
#                 raise ValueError(f"{key} is empty in sample {idx}")

#             if time_len is None:
#                 time_len = stream.shape[0]
#             elif stream.shape[0] != time_len:
#                 raise ValueError(f"Time mismatch in {key} for sample {idx}")

#             sensor_streams.append(stream)

#         sensor_array = np.concatenate(sensor_streams, axis=1)
#         sensor_tensor = torch.tensor(sensor_array, dtype=torch.float32)

#         label_idx = self.label_to_idx[label]
#         label_tensor = torch.tensor(label_idx, dtype=torch.long)

#         return pose_tensor, sensor_tensor, label_tensor








import pickle
import torch
from torch.utils.data import Dataset
import numpy as np

class MMFitDataset(Dataset):
    def __init__(self, pkl_path, label_to_idx=None, use_pose=True, use_sensor=True):
        with open(pkl_path, 'rb') as f:
            self.data = pickle.load(f)

        self.label_to_idx = label_to_idx or self._build_label_map()
        self.use_pose = use_pose
        self.use_sensor = use_sensor

        # Define which sensor modalities to load
        self.sensor_keys = [
            'sw_l_acc', 'sw_l_gyr',
            'sw_r_acc', 'sw_r_gyr', 'sw_r_hr'
        ]

    def _build_label_map(self):
        unique_labels = sorted(set(label for _, label in self.data))
        return {label: idx for idx, label in enumerate(unique_labels)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        modalities, label = self.data[idx]

        # # Load pose data if needed
        # if self.use_pose:
        #     pose_tensor = torch.tensor(modalities['pose_3d'], dtype=torch.float32)
        # else:
        #     pose_tensor = torch.zeros(1)  # Placeholder


        # Load pose data if needed
        if self.use_pose:
            pose = modalities.get('pose_3d')

            # Robust sanity checks
            if pose is None or not isinstance(pose, np.ndarray):
                raise ValueError(f"pose_3d is missing or not an array in sample {idx}")
            if pose.ndim != 2:
                raise ValueError(f"pose_3d is not 2D in sample {idx}, shape: {pose.shape}")
            if pose.shape[0] == 0 or pose.shape[1] == 0:
                raise ValueError(f"pose_3d is empty or featureless in sample {idx}, shape: {pose.shape}")

            # Normalize to fixed length [T=300, 54]
            fixed_length = 300
            current_len = pose.shape[0]

            if current_len > fixed_length:
                pose = pose[:fixed_length, :]
            elif current_len < fixed_length:
                padding = np.zeros((fixed_length - current_len, pose.shape[1]))
                pose = np.concatenate([pose, padding], axis=0)

            pose_tensor = torch.tensor(pose, dtype=torch.float32)
        else:
            pose_tensor = torch.zeros(1)


  

        # Load sensor data if needed
        if self.use_sensor:
            sensor_streams = []
            time_len = None
            for key in self.sensor_keys:
                stream = modalities.get(key)
                if stream.ndim == 1:
                    stream = np.expand_dims(stream, axis=1)
                if stream.shape[0] == 0:
                    raise ValueError(f"{key} is empty in sample {idx}")
                if time_len is None:
                    time_len = stream.shape[0]
                elif stream.shape[0] != time_len:
                    raise ValueError(f"Time mismatch in {key} for sample {idx}")
                sensor_streams.append(stream)
            sensor_array = np.concatenate(sensor_streams, axis=1)
            sensor_tensor = torch.tensor(sensor_array, dtype=torch.float32)
        else:
            sensor_tensor = torch.zeros(1)  # Placeholder

        label_tensor = torch.tensor(self.label_to_idx[label], dtype=torch.long)

        return pose_tensor, sensor_tensor, label_tensor