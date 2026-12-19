# 🫁 Pneumonia Detection from Chest X-Rays (CNN)

A convolutional neural network (Keras / TensorFlow) that classifies chest X-ray images as **Normal** or **Pneumonia**, with full evaluation: classification report, confusion matrix, and correct/incorrect prediction analysis.

## 📊 Results (test set — 624 images)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.99 | 0.35 | 0.52 | 234 |
| Pneumonia | 0.72 | 1.00 | 0.84 | 390 |

- **Accuracy:** 75.5% · **Test loss:** 2.11
- **Confusion matrix:** `[[82, 152], [1, 389]]`

**Takeaway:** the model catches 389 of 390 pneumonia cases (high sensitivity) but flags 152 of 234 healthy X-rays as pneumonia (low specificity, 35%). Likely causes: class imbalance in training (3,883 pneumonia vs 1,333 normal) and no class weighting or threshold tuning. See *Limitations & next steps*.

## 🧠 Approach

- **Data:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — 5,216 training and 624 test images (not included in this repo)
- **Preprocessing:** grayscale → resize to 150×150 → scale pixels to [0, 1]; 80/20 stratified train/validation split of the training folder
- **Model:** 4 convolutional blocks (32 → 64 → 128 → 256 filters, 3×3, ReLU, BatchNorm, MaxPool, Dropout 0.1–0.2) → Dense(128) → Dropout(0.2) → Dense(1, sigmoid) — 3.67M parameters
- **Training:** Adam, binary cross-entropy, batch size 32, 18 epochs, `ReduceLROnPlateau` on validation accuracy

## 🛠️ Tech Stack

`Python` `TensorFlow / Keras` `OpenCV` `NumPy` `Pandas` `Scikit-learn` `Matplotlib` `Seaborn` `Jupyter`

## 🚀 How to Run

```bash
git clone https://github.com/charat-toomer/pneumonia-detection-cnn.git
cd pneumonia-detection-cnn
pip install -r requirements.txt
```

1. Download the dataset from Kaggle (link above)
2. Place it so the folders look like `ChestXRay2017/chest_xray/train/{NORMAL,PNEUMONIA}` and `.../test/{NORMAL,PNEUMONIA}`
3. Run `jupyter notebook pneumonia_detection.ipynb`

## 📁 Project Structure

```
pneumonia-detection-cnn/
├── pneumonia_detection.ipynb   # Data loading, training, evaluation, error analysis
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚠️ Limitations & Next Steps

- The `ImageDataGenerator` augmentation (rotation, shifts, zoom, flip) is currently applied to the validation stream rather than the training data — to be moved to training
- Add class weights or decision-threshold tuning to improve specificity on the ~3:1 imbalanced data
- Report ROC-AUC and try transfer learning (ResNet / EfficientNet); add Grad-CAM to show what the model looks at
- Educational project only — not a medical device and not for clinical use
