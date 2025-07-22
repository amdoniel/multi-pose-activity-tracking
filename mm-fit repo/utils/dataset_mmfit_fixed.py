
import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class MMFit(Dataset):
    def __init__(self, data_path, modalities=None, label_type='action', transform=None):
        self.data_path = data_path
        self.modalities = modalities if modalities is not None else []
        self.label_type = label_type
        self.transform = transform if transform else {}
        self.data = self._load_data()

    def _load_data(self):
        files = os.listdir(self.data_path)
        label_file = [f for f in files if 'labels' in f][0]
        label_path = os.path.join(self.data_path, label_file)
        labels = pd.read_csv(label_path, header=None, names=["start", "end", "label", "gesture"])
        samples = []

        for idx, row in labels.iterrows():
            sample = {'label': int(row['label'])}
            for mod in self.modalities:
                filename = f"{os.path.basename(self.data_path)}_{mod}.npy"
                filepath = os.path.join(self.data_path, filename)
                if os.path.exists(filepath):
                    data_array = np.load(filepath)
                    if idx < data_array.shape[0]:
                        sample[mod] = data_array[idx]
            samples.append(sample)
        return samples

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = self.data[index].copy()
        for mod in self.modalities:
            if mod in sample and mod in self.transform:
                sample[mod] = self.transform[mod](sample[mod])
        return sample
