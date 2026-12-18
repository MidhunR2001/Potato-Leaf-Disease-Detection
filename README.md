Test url link for Potato-Leaf-Disease-Detection
https://potato-leaf-disease-detection-yvbyf6uwxwp7xh3gnblwld.streamlit.app/

Google collab link
https://colab.research.google.com/drive/1HlOVF7TxOYc-JVnfRhseXVdAU-1Z4TXL


# 🥔 Potato Leaf Disease Classification using Deep Learning (CNN)

A Convolutional Neural Network (CNN) built with TensorFlow/Keras that classifies potato leaf images into three categories: **Early Blight**, **Late Blight**, or **Healthy**. The model reaches about **95.6% validation accuracy** on the PlantVillage dataset.

---

## 📌 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Project Workflow](#project-workflow)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Results](#results)
- [How to Run](#how-to-run)
- [Predicting on a New Image](#predicting-on-a-new-image)
- [Project Structure](#project-structure)
- [Limitations & Future Improvements](#limitations--future-improvements)
- [Acknowledgements](#acknowledgements)

---

## Overview

Potato crops are commonly affected by leaf diseases such as Early Blight and Late Blight, which can cause major yield losses if not detected early. This project uses deep learning to automatically identify the disease from a photo of a potato leaf, which could help farmers and agronomists with quick, low-cost diagnosis.

**Problem type:** Multi-class image classification (3 classes)
**Input:** RGB leaf image (224 × 224)
**Output:** Predicted class + confidence score

---

## Dataset

- **Source:** [PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village) (potato subset)
- **Total images:** 2,152
- **Classes (3):**
  | Class | Description |
  |---|---|
  | `Potato___Early_blight` | Leaves infected with Early Blight |
  | `Potato___Late_blight` | Leaves infected with Late Blight |
  | `Potato___healthy` | Healthy leaves |
- **Split:** 80% training (1,722 images) / 20% validation (430 images), using `seed=123`
- **Note:** The healthy class has far fewer images than the two disease classes, so the dataset is imbalanced.

---

## Tech Stack

- **Language:** Python 3
- **Deep learning:** TensorFlow / Keras
- **Visualization:** Matplotlib
- **Numerical computing:** NumPy
- **Environment:** Google Colab (with Google Drive for dataset storage)

---

## Project Workflow

1. **Load data**: images are loaded from Google Drive with `image_dataset_from_directory`, resized to 224×224, batch size 32.
2. **Explore data**: class names are printed and a 3×3 grid of sample leaves is visualized.
3. **Preprocess**: pixel values are normalized from `[0, 255]` to `[0, 1]` using a `Rescaling(1./255)` layer.
4. **Build model**: a CNN with 3 convolutional blocks followed by dense layers.
5. **Compile**: Adam optimizer, sparse categorical cross-entropy loss, accuracy metric.
6. **Train**: 15 epochs with validation monitoring.
7. **Evaluate**: validation loss/accuracy plus accuracy and loss curves.
8. **Predict**: upload a new leaf image and get a predicted disease with a confidence score.
9. **Export**: the trained model is saved as `potato_disease_model.h5`.

---

## Model Architecture

| Layer | Output Shape | Details |
|---|---|---|
| Input | 224 × 224 × 3 | RGB image |
| Conv2D + ReLU | 222 × 222 × 32 | 3×3 kernel, 896 params |
| MaxPooling2D | 111 × 111 × 32 | 2×2 |
| Conv2D + ReLU | 109 × 109 × 64 | 3×3 kernel, 18,496 params |
| MaxPooling2D | 54 × 54 × 64 | 2×2 |
| Conv2D + ReLU | 52 × 52 × 128 | 3×3 kernel, 73,856 params |
| MaxPooling2D | 26 × 26 × 128 | 2×2 |
| Flatten | 86,528 | |
| Dense + ReLU | 128 | |
| Dropout | 128 | rate = 0.5 |
| Dense + Softmax | 3 | One output per class |

**Total parameters:** 11,169,347 (~42.6 MB), all trainable.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Image size | 224 × 224 |
| Batch size | 32 |
| Epochs | 15 |
| Optimizer | Adam |
| Loss | Sparse Categorical Crossentropy |
| Metric | Accuracy |
| Regularization | Dropout (0.5) |
| Validation split | 20% |

**Why these choices?**
- **Adam**: adaptive optimizer that updates weights efficiently.
- **Sparse categorical crossentropy**: suited to integer-encoded labels with multiple classes.
- **Dropout**: reduces overfitting in the dense layer.

---

## Results

| Metric | Value |
|---|---|
| Final training accuracy | ~99.2% |
| **Final validation accuracy** | **95.58%** |
| Final validation loss | 0.1369 |
| Best validation accuracy (epoch 14) | 96.51% |

**Observations**
- Validation accuracy rose from 93.3% (epoch 1) to over 95% by the later epochs.
- Training accuracy (~99%) is higher than validation accuracy (~95.6%), which points to mild overfitting.
- Validation loss fluctuates between epochs, which is typical for a small validation set.

**Sample prediction:** a test leaf image was classified as `Potato___healthy` with **99.92%** confidence.

> 📊 *Tip: add your accuracy/loss plots here, e.g. `![Accuracy](images/accuracy.png)` and `![Loss](images/loss.png)`.*

---

## How to Run

### Option 1: Google Colab (recommended)
1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village) and upload the potato folders to Google Drive at:
   ```
   MyDrive/potato_disease/PlantVillage/
   ├── Potato___Early_blight/
   ├── Potato___Late_blight/
   └── Potato___healthy/
   ```
2. Open `DL_Project.ipynb` in Google Colab.
3. Run all cells in order. Allow Google Drive access when prompted.

### Option 2: Run locally
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install tensorflow matplotlib numpy jupyter
jupyter notebook DL_Project.ipynb
```
Then edit `dataset_path` in the notebook to point to your local dataset folder, and remove the Google Colab-specific cells (`drive.mount`, `files.upload`, `files.download`).

---

## Predicting on a New Image

```python
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

model = load_model("potato_disease_model.h5")

class_names = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']

img = load_img("your_leaf_image.jpg", target_size=(224, 224))
img_array = img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
print("Predicted Disease:", class_names[np.argmax(prediction)])
print("Confidence:", np.max(prediction) * 100, "%")
```

---

## Project Structure

```
├── DL_Project.ipynb            # Main notebook (data loading, training, evaluation, prediction)
├── potato_disease_model.h5     # Trained model (generated after training)
└── README.md
```

---

## Limitations & Future Improvements

- **Class imbalance:** the healthy class is much smaller; consider class weights or oversampling.
- **Data augmentation:** add random flips, rotations, and zoom to improve generalization.
- **Transfer learning:** try MobileNetV2, ResNet50, or EfficientNet for higher accuracy with less training time.
- **Better evaluation:** add a separate test set, a confusion matrix, and precision/recall/F1 per class.
- **Training control:** use `EarlyStopping` and `ModelCheckpoint` to keep the best epoch.
- **Model format:** save in the native `.keras` format instead of legacy `.h5`.
- **Deployment:** build a web app (Streamlit/Flask) or convert to TensorFlow Lite for mobile use.
- **Field conditions:** PlantVillage images are taken in controlled settings; real-world field photos may reduce accuracy.

---

## Acknowledgements

- Dataset: [PlantVillage](https://www.kaggle.com/datasets/arjuntejaswi/plant-village) on Kaggle
- Framework: [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/)

---

## Author

**Midhun R**
GitHub: [MidhunR2001](https://github.com/MidhunR2001)
