# A Framework for Storage Reduction of Vehicular IoT Data

Official code repository for the Master of Science (Computer Science) thesis:

**A Framework for Storage Reduction of Vehicular IoT Data**  
**Author:** Ibrahim Aslam  
**Supervisor:** Dr. Sazia Mahfuz  
**Institution:** Jodrey School of Computer Science, Acadia University (2025/2026)

---

## Overview

Connected vehicles generate high-frequency multivariate sensor streams (accelerometers, gyroscopes, magnetometers, temperature) that create major storage and bandwidth bottlenecks. This project implements a unified **supervised autoencoder + encode-on-change** framework that reduces vehicular IoT storage by **95–98%** while preserving road-surface classification accuracy across three surface types: **Asphalt**, **Cobblestone**, and **Dirt**.

The framework compares four supervised autoencoder backbones—**Transformer**, **CNN-LSTM**, **CNN**, and **MLP**—trained jointly with a 20:1 reconstruction-to-classification loss, and evaluates information retention using a fixed external MLP classifier trained on the original sensor data.

---

## Dataset

All experiments use the **Passive Vehicular Sensors (PVS)** dataset (Menegazzo, 2021):

- **Kaggle Link:** [PVS Passive Vehicular Sensors Datasets](https://www.kaggle.com/ds/1105310)
- **Sampling Rate:** 100 Hz across 56 inertial/environmental sensor channels (tri-axial accelerometer, gyroscope, magnetometer, and temperature)
- **Sessions:** 9 driving sessions (`PVS1`–`PVS9`) across 3 vehicles and 3 drivers
- **Windowing:** `T = 256` samples (`2.56 s` at 100 Hz) with `stride = 128` (50% overlap)
- **Classes:** `asphalt_road`, `cobblestone_road`, `dirt_road`

---

## Repository Structure

| Notebook | Thesis Section | Description |
| :--- | :--- | :--- |
| `01_External_MLP_Classifier.ipynb` | Sec. 3.5.7, 4.3 | Exploratory data analysis, Leave-One-Scenario-Out (LOSO) validation, and training of the fixed external `[256, 128]` GELU MLP classifier used for decoded accuracy evaluation. |
| `02_Transformer_Autoencoder.ipynb` | Sec. 4.2.4 | **Best Model (TAE):** 2-block encoder/decoder, 4 attention heads, width 128, FFN 256, learned positional embeddings, bottleneck 28 (`56/2`), plus correlation heatmap, PCA, and confusion matrices. |
| `03_CNN_Autoencoder.ipynb` | Sec. 4.2.2 | 1D Convolutional supervised autoencoder (`7→5→3` encoder kernels, symmetric decoder, bottleneck 28). |
| `04_CNN_LSTM_Autoencoder.ipynb` | Sec. 4.2.3 | Hybrid Conv1D + Bidirectional LSTM supervised autoencoder (`~628k` parameters, bottleneck 28). |
| `05_MLP_Autoencoder_and_Statistical_Tests.ipynb` | Sec. 4.2.1, 4.8.1 | TimeDistributed MLP autoencoder (`~115k` parameters, bottleneck 28), 10-run MSE evaluation, and pairwise two-sample t-tests across all four models. |
| `06_Transformer_Ablation_Studies.ipynb` | Sec. 4.4–4.7 | Systematic ablations on the Transformer Autoencoder: positional encoding, attention heads, FFN width, latent dimension, depth, normalization/regularization, optimizer/LR schedule, and loss functions. |
| `07_Real_Time_Reduction_Pipeline.ipynb` | Sec. 3.4 | End-to-end encode-on-change runtime pipeline that segments streams into 256-sample windows, assigns majority-vote labels, and logs `Label`, `Start Time`, `Encoded Data`, and `Delay (s)` to CSV only when the surface changes. |

---

## Environment & Requirements

Experiments were run on Google Colab Pro (NVIDIA T4 / A100 GPUs) with:

- Python 3.12
- TensorFlow 2.16 / Keras
- NumPy 1.26
- Pandas 2.x
- scikit-learn 1.4
- Matplotlib 3.8
- SciPy

> **Note on Paths:** Notebooks are configured to mount Google Drive (`/content/drive/MyDrive/...`). Update the dataset and output directory paths at the top of each notebook if running locally or with a custom Drive structure.
