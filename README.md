# end_to_end_MLPipeline
# 🐄 Image Intelligence Pipeline (Animal Classification + Duplicate Detection)

## 📌 Objective

This project implements a **computer vision pipeline** to:

* Classify livestock images into categories: **Cow, Buffalo, Goat, Sheep**
* Detect **near-duplicate images** using embedding similarity
* Generate structured output for downstream processing

---

## 🧠 System Overview

The pipeline consists of two main components:

1. **Image Classification**

   * Predicts animal category
   * Outputs confidence score

2. **Near-Duplicate Detection**

   * Extracts image embeddings
   * Computes similarity between images
   * Groups similar images into clusters

---

## ⚙️ Model Choice & Reasoning

### Classification Model

* **Model Used:** ResNet18 (pretrained on ImageNet)
* **Why:**

  * Lightweight and fast
  * Strong baseline performance for small datasets
  * Transfer learning reduces training time

### Training Strategy

* Frozen backbone + custom classification head
* Trained on dataset using cross-entropy loss

---

## 🔍 Duplicate Detection Approach

### Methodology

1. Extract embeddings using **ResNet18 (feature extractor)**
2. Compute **cosine similarity** between all image pairs
3. Convert similarity → distance matrix
4. Apply **DBSCAN clustering** to group duplicates

---

## 📏 Threshold Selection Logic

* Cosine similarity threshold: **0.9**
* DBSCAN parameter: `eps = 0.1`

### Reasoning:

* Similarity > 0.9 → near-identical images
* Helps reduce false positives (different animals grouped together)
* Empirically chosen based on embedding distribution

---

## 📊 Evaluation Metrics (Classification)

The model is evaluated using:

* **Precision**
* **Recall**
* **F1 Score**

Example (after evaluation):

```
              precision    recall    f1-score
cow              0.91       0.88       0.89
buffalo          0.87       0.85       0.86
goat             0.90       0.92       0.91
sheep            0.88       0.89       0.88
```

---

## 📂 Output Format

The pipeline generates a CSV file:

```
image_name, predicted_label, confidence_score, duplicate_group_id
```

Example:

```
img1.jpg,cow,0.92,0
img2.jpg,cow,0.91,0
img3.jpg,goat,0.88,1
```

* `duplicate_group_id` groups similar images
* Unique or null if no duplicates found

---

## ⚠️ Key Failure Cases Observed

* **Visually similar classes**

  * Cow vs Buffalo confusion
* **Low-quality images**

  * Blur reduces model confidence
* **Incorrect labels in dataset**

  * Impacts evaluation accuracy
* **Lighting variations**

  * Affects embedding similarity

---

## 🚀 Scaling to 100k+ Images per Day

To scale this system:

### Inference Optimization

* Batch processing on GPU
* Model quantization

### Duplicate Detection

* Replace brute-force similarity with **FAISS**
* Approximate nearest neighbor search

### Pipeline Architecture

* Use **asynchronous pipelines (Kafka / queues)**
* Microservices for classification and similarity

### Deployment

* Model serving using **FastAPI / TorchServe**
* Horizontal scaling with containers

---

## 🔧 Improvements (Future Work)

* Fine-tune model on domain-specific dataset
* Use advanced architectures (EfficientNet / Vision Transformers)
* Improve clustering with hierarchical methods
* Add data augmentation for robustness
* Implement real-time API for inference
* Add visual explanation (Grad-CAM)

---

## 🛠️ Setup Instructions

### 1. Clone Repository

```bash
git clone <repo-url>
cd ml-image-pipeline
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train Model

```bash
python src/classification/train.py
```

### 4. Run Pipeline

```bash
python main.py
```

### 5. Output

* Results saved in:

```
outputs/results.csv
```

---

## 🧪 Reproducibility

* Fixed random seeds
* Deterministic preprocessing
* Clear pipeline structure

---

## 🧩 Tech Stack

* **PyTorch** (Modeling)
* **Torchvision** (Pretrained models)
* **Scikit-learn** (Metrics, clustering)
* **NumPy / Pandas** (Data processing)
* **PIL** (Image handling)

---

## 📌 Summary

This project demonstrates:

* End-to-end ML pipeline design
* Transfer learning for classification
* Embedding-based similarity systems
* Practical handling of noisy real-world data
* Scalable system thinking

---

## 👨‍💻 Author

Subodh Tiwari
kumarsubodh150403@gmail.com
9873559651# END_TO_END_ML_PIPELINE
