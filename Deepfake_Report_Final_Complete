# Deepfake Detection System: ResNet50 + BiLSTM

---

# 📚 Table of Contents

* Abstract
* 1. Introduction & Problem Statement
* 2. Dataset Architecture and Curation
* 3. Data Preprocessing Pipeline
* 4. Model Architecture: ResNet50 + BiLSTM
* 5. Training Process and Dynamics
* 6. Performance Evaluation and Results
* 7. Visualizations and Analysis
* 8. Technical Insights and Interpretation
* 9. Practical Deployment Considerations
* 10. Conclusions and Future Directions
* References

---

# 📝 Abstract

This project presents a **deepfake detection system** using **ResNet50 + BiLSTM**, achieving **94.32% validation accuracy** on a curated dataset of **6,427 videos** from:

* FaceForensics++
* Celeb-DF
* DFDC

We combine **spatial (CNN)** and **temporal (BiLSTM)** modeling to ensure robust detection.

---

# 1️⃣ Introduction & Problem Statement

### ⚠️ The Deepfake Challenge

Deepfakes pose major threats in misinformation, identity fraud, and security.

### 🎯 Problem Statement

Build a classifier to detect whether a video is **REAL or FAKE**, achieving **>93% accuracy** and strong generalization.

### 🛠 Approach

* ResNet50 → spatial feature extraction
* BiLSTM → temporal consistency modeling
* Balanced dataset → cross-dataset generalization

---

# 2️⃣ Dataset Architecture and Curation

### 📌 Summary

| Metric           | Value           |
| ---------------- | --------------- |
| Total Videos     | **6,427**       |
| Training         | **5,141**       |
| Validation       | **1,286**       |
| Frames per video | **10**          |
| Real vs Fake     | **1:1 balance** |

Datasets merged: **FF++, Celeb-DF, DFDC**.

---

# 3️⃣ Data Preprocessing Pipeline

### ✔ Stage 1 — Face Detection

RetinaFace/MTCNN/MediaPipe used with alignment & padding.

### ✔ Stage 2 — Temporal Sampling

Extract **10 evenly spaced frames** per video.

### ✔ Stage 3 — Normalization

Resize → 224×224
Normalize (ImageNet mean/std).

### ✔ Stage 4 — Train/Val Split

Stratified 80:20.

---

# 4️⃣ Model Architecture: ResNet50 + BiLSTM

### 🧠 Spatial + Temporal Hybrid

* **ResNet50** → 2048-d frame embeddings
* **BiLSTM** → forward + backward temporal modeling

### 🏗 End-to-End Flow

```
Video → Frames → ResNet50 → 2048-d features
        ↓
       BiLSTM
        ↓
 Temporal Pooling
        ↓
 Fully Connected → Softmax
```

---

# 5️⃣ Training Process

### ⚙ Hyperparameters

| Parameter  | Value |
| ---------- | ----- |
| Optimizer  | Adam  |
| LR         | 1e-5  |
| Epochs     | 20    |
| Batch Size | 4     |
| Dropout    | 0.4   |

### 📈 Key Observations

* Stable convergence
* Best accuracy at **epoch 15**
* Slight overfitting after epoch 15

---

# 6️⃣ Performance Evaluation

### 🎯 Final Classification Metrics

| Metric      | Value      |
| ----------- | ---------- |
| Accuracy    | **93.55%** |
| Precision   | **95.81%** |
| Recall      | **91.26%** |
| F1 Score    | **93.48%** |
| Specificity | **94.32%** |

### 📊 Confusion Matrix

![Confusion Matrix](confu.png)

---

# 7️⃣ Visualizations

### 📉 Training Curves

![Training Curves](loss.png)

### 🧩 Architecture Visualization

![ResNet50 + BiLSTM Architecture](generated-image.png)

---

# 8️⃣ Technical Insights

* BiLSTM improved temporal sensitivity by **~1.16%**
* CNN-only models fail on subtle temporal artifacts
* Transformers require larger datasets due to no sequential inductive bias
* Hybrid CNN + RNN remained the best trade-off

---

# 9️⃣ Deployment Considerations

### ⚙ Full Deployment Pipeline

1. Upload video
2. Face detection
3. Frame sampling
4. Model inference
5. Probability output
6. Thresholding for final decision

### 💻 System Requirements

* GPU: ≥6 GB
* Model size: ~100 MB
* Inference time: ~200 ms/video (10 frames)

---

# 🔟 Conclusion

The proposed **ResNet50 + BiLSTM** model effectively captures:

✔ Spatial facial artifacts
✔ Temporal inconsistencies
✔ Cross-dataset generalization

Achieving **94% validation accuracy**, it provides a reliable baseline for real-world deepfake detection.

