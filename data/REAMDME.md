# MM-Fit Dataset

## Overview  
The MM-Fit dataset is a multimodal benchmark for **Human Activity Recognition (HAR)** with a focus on **fitness-related activities**. It combines **pose data** (3D skeleton joints) and **IMU sensor data** (accelerometer and gyroscope readings) collected from multiple wearable devices.  

This dataset was originally introduced in *Fritsch et al., UbiComp 2020* and has since become a strong benchmark for testing unimodal and multimodal activity recognition models.  
 URL: https://github.com/amdoniel/mm-fit.git
---

## Structure  
The dataset is organized into **21 recording sessions**:  
```
w00, w01, w02, … , w20
```

Each session includes:  
- **Pose data** (`pose_3d.npy`) – 3D coordinates of 18 body joints across frames.  
- **IMU data** (multiple `.npy` files) – accelerometer and gyroscope streams from smartwatches, smartphones, and earbuds.  
- **Labels** (`labels.csv`) – activity annotations with start/end times, repetition counts, and activity class.  

Example folder layout:  
```
mm-fit/
├── w00/
│   ├── pose_3d.npy
│   ├── sw_l_acc.npy
│   ├── sw_l_gyr.npy
│   ├── sw_r_acc.npy
│   ├── sw_r_gyr.npy
│   ├── sp_r_acc.npy
│   ├── sp_r_gyr.npy
│   ├── eb_l_acc.npy
│   ├── eb_l_gyr.npy
│   └── labels.csv
├── w01/
│   └── ...
└── manifest.json
```

---

## Modalities  
### Pose Modality  
- **Shape**: `[150, 18, 3]` per window  
- **Description**: 18 joints in 3D space (x, y, z).  
- **Usefulness**: Captures **spatial body posture**, ideal for distinguishing exercises like squats vs jumping jacks.  

### IMU Modality  
- **Shape**: `[250, 24]` per window  
- **Description**: Accelerometer & gyroscope readings from multiple wearables.  
- **Usefulness**: Captures **temporal motion patterns**, robust even under occlusion or poor camera angles.  

### Labels  
- CSV format: `[start_frame, end_frame, repetitions, activity]`.  
- **Classes**: 11 activity classes (10 exercises + 1 non-activity).  

---

## Preprocessing (used in this project)  
1. **Synchronization** – Align pose (150 frames) with IMU (250 timesteps) using timestamps.  
2. **Normalization** –  
   - Pose: joint coordinates normalized relative to hip center.  
   - IMU: z-score normalization applied per channel.  
3. **Segmentation** – Fixed-length sliding windows:  
   - Pose: `[150, 18, 3]`  
   - IMU: `[250, 24]`  
4. **Label balancing** – Class 10 (non-activity) was downsampled (ratios 0.1, 0.25, 0.5) to reduce imbalance.  

---

## Splits  
Following prior work, the dataset is divided into **fixed splits** for training and evaluation:  

- **Train**: `w01, w02, w03, w04, w06, w07, w08, w16, w17, w18`  
- **Val**: `w14, w15, w19`  
- **Test**: `w09, w10, w11`  
- **Unseen Test**: `w00, w05, w12, w13, w20`  

This ensures **fair comparison** with published MM-Fit benchmarks.  

---

## Citation  
If you use this dataset, cite the original paper:  

```
@inproceedings{fritsch2020mmfit,
  title={MM-Fit: Multimodal Deep Learning for Human Fitness Activity Recognition},
  author={Fritsch, Simon and others},
  booktitle={Proceedings of the ACM International Joint Conference on Pervasive and Ubiquitous Computing},
  year={2020}
}
```