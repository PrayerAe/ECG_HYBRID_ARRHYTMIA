# Multiscale Image Representation of ECG Signals using Deep Hybrid Models for Robust Arrhythmia Diagnosis

Klasifikasi aritmia jantung berbasis sinyal EKG menggunakan representasi scalogram (Continuous Wavelet Transform) dan model deep learning hybrid CNN-LSTM. Project ini membandingkan tiga arsitektur: **CNN-LSTM Hybrid**, **CNN-Only**, dan **LSTM-Only**.

## Hasil Utama

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **CNN-LSTM Hybrid** | **95.38%** | **96.61%** | **95.38%** | **95.79%** |
| CNN-Only | 91.85% | 96.04% | 91.85% | 93.40% |
| LSTM-Only | 89.71% | 94.78% | 89.71% | 91.48% |

Model terbaik: **CNN-LSTM Hybrid** dengan akurasi 95.38%.

## Pipeline

1. **Preprocessing** - Bandpass filtering (0.5-50 Hz, orde 4) untuk menghilangkan noise
2. **CWT Transformation** - Konversi sinyal 1D ke scalogram 2D (64x64) menggunakan Morlet wavelet
3. **Data Balancing** - Undersampling kelas mayoritas + oversampling dengan augmentasi kelas minoritas (8,000 sampel/kelas)
4. **Training** - Pelatihan 3 model dengan early stopping (patience=7)
5. **Evaluation** - Accuracy, confusion matrix, sensitivity per kelas, perbandingan model

## Dataset

**MIT-BIH Arrhythmia Database** (versi Kaggle) - 48 rekaman EKG, durasi 30 menit, tersegmentasi per detak jantung (187 sampel/detak).

| Kelas | Label | Deskripsi |
|---|---|---|
| 0 | N | Normal Beat |
| 1 | S | Supraventricular Premature Beat |
| 2 | V | Ventricular Premature Beat |
| 3 | F | Fusion Beat |
| 4 | Q | Unknown Beat |

- Training set: 87,554 sampel (sebelum balancing) → 40,000 sampel (setelah balancing)
- Test set: 21,892 sampel

Download dataset dari [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) dan letakkan file CSV di folder `kaggle_dataset/`.

## Arsitektur Model

### CNN-LSTM Hybrid (692,549 parameter)
- **CNN Feature Extractor**: 3 blok Conv2d + BatchNorm + ReLU + MaxPool (1 → 32 → 64 → 128 channel)
- **LSTM Temporal**: Input 8x1024 (spatial rows sebagai time steps), hidden size 128
- **Classifier**: Fully connected → 5 kelas

### CNN-Only (118,213 parameter)
- 3 blok konvolusi + adaptive average pooling + fully connected

### LSTM-Only (153,477 parameter)
- 2 layer LSTM (128 → 64 hidden units) + fully connected

## Konfigurasi Training

| Parameter | Nilai |
|---|---|
| Batch Size | 64 |
| Epochs | 30 |
| Learning Rate | 0.001 |
| Weight Decay | 0.0001 |
| Optimizer | Adam |
| Validation Split | 20% |
| Early Stopping Patience | 7 |

## Struktur Project

```
ECG/
├── EKG.ipynb                      # Notebook utama (seluruh pipeline)
├── kaggle_dataset/                # Dataset MIT-BIH (tidak di-track git)
│   ├── mitbih_train.csv
│   ├── mitbih_test.csv
│   ├── ptbdb_abnormal.csv
│   └── ptbdb_normal.csv
├── model_cnn_lstm_hybrid.pth      # Weights model hybrid
├── model_cnn_only.pth             # Weights model CNN
├── model_lstm_only.pth            # Weights model LSTM
├── 01_class_distribution.png      # Visualisasi distribusi kelas
├── 02_ecg_signals_raw.png         # Sinyal EKG mentah per kelas
├── 03_bandpass_filter.png         # Perbandingan sebelum/sesudah filter
├── 04_scalograms_per_class.png    # Scalogram CWT per kelas
├── 05_data_balancing.png          # Distribusi sebelum/sesudah balancing
├── 06_confusion_matrices.png      # Confusion matrix 3 model
├── 07_per_class_sensitivity.png   # Sensitivity per kelas
├── 08_model_comparison.png        # Perbandingan metrik 3 model
├── 09_training_history.png        # Kurva training (loss & accuracy)
└── 10_normalized_confusion_matrix.png  # Normalized CM model hybrid
```

## Requirements

- Python 3.8+
- PyTorch 2.x (dengan CUDA untuk GPU)
- NumPy, Pandas
- Matplotlib, Seaborn
- PyWavelets (`pywt`)
- SciPy
- Scikit-learn
- tqdm

Install dependencies:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn PyWavelets scipy scikit-learn tqdm
```

## Cara Menjalankan

1. Clone repository dan download dataset dari Kaggle
2. Letakkan file CSV dataset di folder `kaggle_dataset/`
3. Buka dan jalankan `EKG.ipynb` secara berurutan

## Resource Requirements

| Resource | Estimasi |
|---|---|
| Disk (dataset + model) | ~562 MB |
| Peak RAM | ~1.5 - 2 GB |
| Peak GPU VRAM | ~200 - 400 MB |
| Waktu training (GPU) | ~15-30 menit (RTX 3050) |
