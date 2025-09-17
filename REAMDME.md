# Human Activity Recognition with MM-Fit: Unimodal and Multimodal Deep Learning Approaches

This repository contains the full implementation of the experiments conducted for my MSc Dissertation, which investigated Human Activity Recognition (HAR) using the MM-Fit dataset.  
The study compares **unimodal models** (CNN-only using pose data, LSTM-only using IMU data) against a **multimodal fusion model** (CNN+LSTM).  
The work builds on the motivation that **pose captures spatial information while IMU captures temporal dynamics**, and their integration improves recognition performance.

---

## 1. Project Objectives

The repository provides the following:

- Scripts to train unimodal (CNN-only, LSTM-only) and multimodal (CNN+LSTM fusion) models.  
- Pre-processing pipeline for the MM-Fit dataset (pose and IMU modalities).  
- Evaluation scripts for generating metrics (accuracy, F1-score, precision, recall) and plots (learning curves, confusion matrices, per-class F1).  
- Results comparing unimodal vs. multimodal approaches.  

This setup allows any researcher to **replicate the experimental pipeline** and confirm the performance improvements achieved by multimodal fusion.

---

## 2. Repository Structure

```
MMFit-HAR-Dissertation/
│
├── README.md                  # Project overview (this file)
├── requirements.txt           # Dependencies list
├── environment.yml            # Optional conda environment
│
├── data/                      # Dataset instructions
│   ├── prep/manifest.json
│   ├── README.md              # Instructions to download MM-Fit
│   └── samples/               # Tiny example files
│
├── scripts/                   # Training and plotting scripts
│   ├── train_fixed_split.py       # Multimodal CNN+LSTM
│   ├── train_fixed_split_cnn.py   # CNN-only
│   ├── train_fixed_split_lstm.py  # LSTM-only
│   ├── plot_multimodal.py         # Plots for CNN+LSTM
│   ├── plot_cnn.py                # Plots for CNN-only
│   └── plot_lstm.py               # Plots for LSTM-only
│
├── models/                    # Architectures
│   ├── deep_bilstm_model.py   # Fusion (CNN+LSTM)
│   ├── unimodal/
│   │   ├── pose_cnn_model.py  # CNN-only
│   │   └── deep_lstm_model.py # LSTM-only
│
├── utils/                     # Reusable utilities
│   ├── dataset.py
│   ├── data_transforms.py
│   └── helpers.py
│
├── results/                   # Experiment outputs
│   ├── fixed_split_metrics.pkl
│   ├── plots_fixed/           # Accuracy/loss curves, confusion matrices
│   └── README.md
│
└── docs/                      # Methodology diagrams and figures
    ├── methodology_flowchart.png
    ├── model_architecture.png
    └── sample_results.png
```

---

## 3. Dataset (MM-Fit)

The experiments are based on the **MM-Fit dataset**, which integrates:

- **3D Pose data** (18 joints in 3D space).  
- **IMU data** (accelerometer and gyroscope from wearables).  
- **Activity annotations** (ground truth labels).  

> ⚠️ The dataset is **not included in this repository** due to size and licensing.  
Instead:  
1. Download MM-Fit from the [official source](https://github.com/ubicomplab/mm-fit).  
2. Extract all sessions (`w00.zip` … `w20.zip`) into the `data/` folder.  
3. Ensure `prep/manifest.json` is present inside `data/`.

Example structure:

```
data/
├── w00/
├── w01/
├── ...
└── prep/manifest.json
```

---

## 4. How to Run Experiments

### Setup Environment
```bash
conda create -n mmfit python=3.9
conda activate mmfit
pip install -r requirements.txt
```

### Training

- **Multimodal CNN+LSTM fusion**  
```bash
python scripts/train_fixed_split.py
```

- **Pose-only CNN**  
```bash
python scripts/train_fixed_split_cnn.py
```

- **IMU-only LSTM**  
```bash
python scripts/train_fixed_split_lstm.py
```

Each script will save training history and metrics into `results/`.

---

## 5. Evaluation & Visualisation

After training, plots can be generated for accuracy/loss curves, confusion matrices, and per-class F1 scores:

```bash
python scripts/plot_multimodal.py
python scripts/plot_cnn.py
python scripts/plot_lstm.py
```

Plots are saved in `results/plots_fixed/`.

---

## 6. Key Experimental Settings

- Epochs: **25**  
- Batch size: **32**  
- Drop ratio (downsampling class 10): **0.1, 0.25, 0.5**  
- Label smoothing: **0.05, 0.1**  
- Optimizer: Adam (`lr=0.001`, `weight_decay=1e-4`)  
- Early stopping: patience = 5  
- Scheduler: ReduceLROnPlateau  

These settings were systematically varied to evaluate robustness across unimodal and multimodal approaches.

---

## 7. Results Summary

- **CNN+LSTM fusion consistently outperformed CNN-only and LSTM-only.**  
- Pose and IMU modalities provided complementary strengths:  
  - Pose captured spatial body dynamics.  
  - IMU captured fine-grained temporal patterns.  
- Fusion improved recognition, especially on unseen test sessions.  

Detailed results, including per-class F1 and confusion matrices, are available in `results/plots_fixed/`.

---

## 8. Reproducibility & Citation

Random seeds were fixed, runs were logged, and all preprocessing/model scripts are provided for full reproducibility.  

If you use this repository, please cite the MM-Fit dataset:

```
@inproceedings{fritsch2021mmfit,
  title={MM-Fit: Multimodal Fitness Dataset for Human Activity Recognition},
  author={Fritsch, Jonas and others},
  booktitle={UbiComp},
  year={2021}
}
