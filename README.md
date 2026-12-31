# Solar Panel Dust Detection Using Deep Learning

---

## Overview

**Solar Panel Dust Detection** is a Computer Vision and Deep Learning project designed to automatically identify dust accumulation on photovoltaic (PV) solar panels using digital images.

Dust and surface contamination can reduce the sunlight reaching solar cells and potentially affect energy generation. Regular inspection helps identify panels that may require cleaning or maintenance.

This project explores the application of Artificial Intelligence to analyze solar panel images, recognize visible contamination patterns, and classify panel cleanliness levels.

### Detection Categories

- **Clean:** No significant visible dust accumulation.
- **Dusty:** Noticeable dust or surface contamination.
- **Heavily Dusty:** Extensive visible dust accumulation.

The classification categories can be adjusted according to the selected dataset and annotation guidelines.

### Key Features

- Solar panel image classification.
- Automated visual dust inspection.
- Image preprocessing and augmentation.
- CNN-based feature extraction.
- Transfer learning with pretrained models.
- Model performance evaluation.
- Visual prediction analysis.
- Potential API and web application integration.

### Research Areas

- Artificial Intelligence
- Computer Vision
- Deep Learning
- Image Processing
- Convolutional Neural Networks
- Transfer Learning
- Renewable Energy Technology
- Predictive Maintenance

> **Project Status:** This repository is being established as a research and development project. The architecture and code examples are proposed implementation guidance. Model accuracy, experimental results, and deployment capabilities should be updated after actual implementation.

---

# Project Objectives

1. Develop an automated solar panel dust classification system.
2. Collect and organize solar panel image datasets.
3. Perform image preprocessing and augmentation.
4. Extract meaningful visual features using deep learning.
5. Train CNN-based classification models.
6. Explore transfer learning with pretrained architectures.
7. Compare models using classification metrics.
8. Investigate explainable AI for visual predictions.
9. Explore automated solar panel inspection and maintenance support.

---

# System Architecture

## 1. High-Level System Architecture

The proposed architecture follows an end-to-end Computer Vision pipeline.

```mermaid
flowchart TD
    A["Solar Panel Images"]

    subgraph INPUT["Image Acquisition Layer"]
        B["Camera Images"]
        C["Drone Images"]
        D["Image Dataset"]
    end

    subgraph PREPROCESS["Preprocessing Layer"]
        E["Image Validation"]
        F["Image Resizing"]
        G["Normalization"]
        H["Data Augmentation"]
    end

    subgraph VISION["Computer Vision Layer"]
        I["Visual Feature Extraction"]
        J["CNN Architecture"]
        K["Transfer Learning"]
    end

    subgraph TRAINING["Model Training Layer"]
        L["Training Dataset"]
        M["Validation Dataset"]
        N["Hyperparameter Optimization"]
    end

    subgraph PREDICTION["Prediction Layer"]
        O["Clean"]
        P["Dusty"]
        Q["Heavily Dusty"]
    end

    subgraph EVALUATION["Evaluation Layer"]
        R["Accuracy and F1-score"]
        S["Confusion Matrix"]
        T["Prediction Report"]
    end

    A --> B
    A --> C
    A --> D
    B --> E
    C --> E
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    I --> K
    J --> L
    K --> L
    L --> M
    M --> N
    N --> O
    N --> P
    N --> Q
    O --> R
    P --> R
    Q --> R
    R --> S
    S --> T
```

### Architecture Components

| Layer | Responsibility |
|---|---|
| Image Acquisition | Collect images using cameras, drones, or datasets |
| Preprocessing | Resize, normalize, and validate images |
| Data Augmentation | Improve training image diversity |
| Feature Extraction | Learn dust-related visual patterns |
| Deep Learning | Train CNN and transfer learning models |
| Classification | Identify panel cleanliness categories |
| Evaluation | Measure model performance |
| Prediction | Generate classification results |

## 2. Model Architecture

The proposed CNN architecture learns visual characteristics from solar panel images.

```mermaid
flowchart TD
    A["Input Image 224 × 224 × 3"]
    B["Convolution 32 Filters"]
    C["ReLU Activation"]
    D["Max Pooling"]
    E["Convolution 64 Filters"]
    F["Max Pooling"]
    G["Convolution 128 Filters"]
    H["Global Average Pooling"]
    I["Dense Layer"]
    J["Dropout"]
    K["Softmax Classification"]
    L["Clean / Dusty / Heavily Dusty"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
```

## 3. Recommended Project Structure

```text
Solar-Panels-Dust-Detection/
│
├── data/
│   ├── raw/
│   │   ├── clean/
│   │   ├── dusty/
│   │   └── heavily_dusty/
│   │
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_image_preprocessing.ipynb
│   ├── 03_data_augmentation.ipynb
│   ├── 04_cnn_model_training.ipynb
│   ├── 05_transfer_learning.ipynb
│   └── 06_model_evaluation.ipynb
│
├── src/
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocessing.py
│   │
│   ├── models/
│   │   ├── cnn_model.py
│   │   ├── transfer_learning.py
│   │   └── predict.py
│   │
│   ├── training/
│   │   └── train.py
│   │
│   ├── evaluation/
│   │   └── evaluate.py
│   │
│   └── visualization/
│       └── plots.py
│
├── models/
│   └── .gitkeep
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_prediction.py
│
├── app/
│   └── app.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Dataset

## Recommended Dataset Sources

The project requires labeled solar panel images representing different cleanliness conditions.

Potential dataset sources:

- [Kaggle — Solar Panel Dust Datasets](https://www.kaggle.com/datasets?search=solar+panel+dust)
- [Kaggle — Solar Panel Images](https://www.kaggle.com/datasets?search=solar+panel+images)
- [Roboflow Universe — Solar Panel Datasets](https://universe.roboflow.com/search?q=solar%20panel)
- [Google Dataset Search](https://datasetsearch.research.google.com/)

Before using a dataset, check its license, image quality, label definitions, and suitability for the intended classification task.

## Dataset Organization

```text
data/raw/
│
├── clean/
│   ├── clean_001.jpg
│   ├── clean_002.jpg
│   └── ...
│
├── dusty/
│   ├── dusty_001.jpg
│   ├── dusty_002.jpg
│   └── ...
│
└── heavily_dusty/
    ├── heavily_dusty_001.jpg
    ├── heavily_dusty_002.jpg
    └── ...
```

### Suggested Dataset Labels

| Class ID | Class Name | Description |
|---|---|---|
| 0 | Clean | No significant visible dust |
| 1 | Dusty | Moderate visible contamination |
| 2 | Heavily Dusty | Extensive visible contamination |

These are proposed labels. If the dataset supports only two categories, configure the project as binary classification instead.

---

# Computer Vision and Image Processing

## 1. Image Loading

OpenCV can load and display solar panel images.

```python
import cv2
import matplotlib.pyplot as plt

image_path = "data/raw/dusty/dusty_001.jpg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )

image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

plt.imshow(image)
plt.title("Solar Panel Image")
plt.axis("off")
plt.show()
```

## 2. Image Resizing

```python
import cv2

IMAGE_SIZE = (224, 224)

image = cv2.imread(
    "data/raw/dusty/dusty_001.jpg"
)

resized_image = cv2.resize(
    image,
    IMAGE_SIZE
)

print("Image shape:", resized_image.shape)
```

## 3. Image Normalization

```python
import numpy as np

normalized_image = (
    resized_image.astype(np.float32) / 255.0
)

print("Minimum:", normalized_image.min())
print("Maximum:", normalized_image.max())
```

## 4. Data Augmentation

Image augmentation introduces reasonable visual variation during training.

```python
import tensorflow as tf

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1)
])
```

Apply augmentation only to training data. Avoid transformations that change the meaning of dust patterns or create unrealistic images.

---

# Deep Learning Model Development

## 1. CNN Model

Convolutional Neural Networks are effective for learning spatial patterns in image data.

The proposed CNN uses:

- Convolutional layers for feature extraction.
- ReLU activation for nonlinear learning.
- Max pooling for spatial reduction.
- Global average pooling for feature aggregation.
- Dropout for regularization.
- Softmax for multiclass classification.

## 2. Build CNN Using TensorFlow

```python
import tensorflow as tf
from tensorflow.keras import layers, models

NUM_CLASSES = 3

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    layers.GlobalAveragePooling2D(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.4),

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])

model.summary()
```

## 3. Compile the Model

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
```

Use `sparse_categorical_crossentropy` when labels are integer class IDs rather than one-hot encoded vectors.

## 4. Train the Model

Assuming `train_ds` and `validation_ds` are prepared TensorFlow datasets:

```python
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_solar_dust_model.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

history = model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=30,
    callbacks=callbacks
)
```

---

# Transfer Learning

Transfer learning uses pretrained models to extract visual features and adapt them to solar panel dust classification.

### Recommended Architectures

| Model | Main Advantage |
|---|---|
| MobileNetV2 | Lightweight and efficient inference |
| MobileNetV3 | Optimized for mobile and edge devices |
| EfficientNetB0 | Efficient feature extraction |
| ResNet50 | Deep residual learning |
| DenseNet121 | Dense feature reuse |

## MobileNetV2 Implementation

```python
import tensorflow as tf

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(
    shape=(224, 224, 3)
)

x = tf.keras.applications.mobilenet_v2.preprocess_input(
    inputs
)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    3,
    activation="softmax"
)(x)

transfer_model = tf.keras.Model(
    inputs,
    outputs
)

transfer_model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

transfer_model.summary()
```

This example expects three classes and one-hot encoded labels. Use sparse categorical loss for integer labels.

After training the classification head, selected pretrained layers can be fine-tuned with a lower learning rate.

---

# Model Evaluation

Model evaluation determines how well the trained system recognizes different dust conditions.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Macro F1-score
- Per-class Recall

For an imbalanced dataset, macro F1-score and class-wise recall provide useful information beyond overall accuracy.

## 1. Classification Report

```python
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report
)

# Assumes test_ds returns integer labels
# and does not shuffle the test images.

y_true = np.concatenate([
    labels.numpy()
    for _, labels in test_ds
])

probabilities = model.predict(test_ds)

y_pred = np.argmax(
    probabilities,
    axis=1
)

print(
    "Accuracy:",
    accuracy_score(y_true, y_pred)
)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Clean",
            "Dusty",
            "Heavily Dusty"
        ]
    )
)
```

## 2. Confusion Matrix

```python
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

matrix = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Solar Panel Dust Detection")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.show()
```

## 3. Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | TBD | TBD | TBD | TBD |
| MobileNetV2 | TBD | TBD | TBD | TBD |
| EfficientNetB0 | TBD | TBD | TBD | TBD |
| ResNet50 | TBD | TBD | TBD | TBD |
| DenseNet121 | TBD | TBD | TBD | TBD |

*All metrics are TBD until experiments are executed. No unverified model results are claimed.*

---

# Solar Panel Dust Prediction

Once trained, the model can classify an unseen solar panel image.

```python
import tensorflow as tf
import numpy as np

CLASS_NAMES = [
    "Clean",
    "Dusty",
    "Heavily Dusty"
]

def predict_dust_level(model, image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    image_array = tf.keras.utils.img_to_array(
        image
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    return {
        "prediction": CLASS_NAMES[predicted_index],
        "confidence": float(
            probabilities[predicted_index]
        ),
        "probabilities": {
            name: float(score)
            for name, score in zip(
                CLASS_NAMES,
                probabilities
            )
        }
    }
```

### Example Usage

```python
result = predict_dust_level(
    model,
    "data/raw/dusty/dusty_001.jpg"
)

print("Prediction:", result["prediction"])

print(
    "Confidence:",
    round(result["confidence"] * 100, 2),
    "%"
)
```

The inference preprocessing and class order must match the training pipeline.

Model confidence is not a direct measurement of dust coverage, energy loss, or cleaning urgency.

---

# Advanced Computer Vision: Dust Localization

A future extension can move beyond image classification and identify the exact regions containing visible dust.

### Potential Techniques

- YOLO object detection.
- U-Net image segmentation.
- Mask R-CNN.
- DeepLab semantic segmentation.
- Grad-CAM visual explanations.

### Proposed Localization Architecture

```mermaid
flowchart TD
    A["Solar Panel Image"]
    B["Image Preprocessing"]
    C["Detection / Segmentation Model"]
    D["Dust Region Identification"]
    E["Bounding Boxes or Segmentation Masks"]
    F["Visible Dust Coverage Estimation"]
    G["Inspection Report"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

Object detection requires bounding-box annotations. Segmentation requires pixel-level masks. A classification-only dataset cannot directly train these tasks.

---

# Optional Deployment Architecture

The trained model could be integrated into a web application for solar panel inspection.

```mermaid
flowchart TD
    A["Solar Technician"]
    B["React / Next.js Frontend"]
    C["Image Upload"]
    D["FastAPI Backend"]
    E["Image Validation"]
    F["Preprocessing Pipeline"]
    G["Trained Deep Learning Model"]
    H["Dust Classification"]
    I["Prediction API Response"]
    J["Inspection Dashboard"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
```

### Suggested Technologies

| Component | Technology |
|---|---|
| Frontend | React / Next.js |
| Backend | FastAPI |
| AI Model | TensorFlow / PyTorch |
| Image Processing | OpenCV / Pillow |
| Database | PostgreSQL |
| Deployment | Docker |

## Example FastAPI Endpoint

```python
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import numpy as np
import tensorflow as tf

app = FastAPI(
    title="Solar Panel Dust Detection API",
    description="Research demonstration for image classification"
)

model = tf.keras.models.load_model(
    "models/best_solar_dust_model.keras"
)

CLASS_NAMES = [
    "Clean",
    "Dusty",
    "Heavily Dusty"
]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in {
        "image/jpeg",
        "image/png"
    }:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported."
        )

    try:
        image_bytes = await file.read()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image = image.resize((224, 224))

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        probabilities = model.predict(
            image_array,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        return {
            "prediction": CLASS_NAMES[predicted_index],
            "confidence": float(
                probabilities[predicted_index]
            )
        }

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to process the uploaded image."
        )
```

The example assumes the saved model expects RGB values in the 0–255 range. Apply the exact same preprocessing used during training. Production systems should also enforce upload-size limits and secure image handling.

---

# Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Image Processing | OpenCV, Pillow |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Deep Learning | TensorFlow, Keras |
| Alternative Framework | PyTorch |
| Computer Vision | CNN, YOLO, U-Net |
| Transfer Learning | MobileNetV2, ResNet50, EfficientNet |
| Model Evaluation | Scikit-learn |
| API Development | FastAPI |
| Frontend | React, Next.js |
| Database | PostgreSQL |
| Deployment | Docker |
| Version Control | Git, GitHub |

---

# Installation and Setup

## Prerequisites

- Python 3.10+
- pip
- Git
- Jupyter Notebook
- Optional GPU with compatible drivers

## Clone Repository

```bash
git clone https://github.com/Hazrat-Ali9/Solar-Panels-Dust-Detection.git

cd Solar-Panels-Dust-Detection
```

## Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn
pip install opencv-python pillow scikit-learn
pip install tensorflow jupyter
```

Optional API dependencies:

```bash
pip install fastapi uvicorn python-multipart
```

## Dataset Preparation

Organize the downloaded images into the recommended class directories.

Keep training, validation, and test sets separate. Images of the same physical solar panel and near-duplicate photographs should not appear across different splits.

## Run Jupyter Notebook

```bash
jupyter notebook
```

Recommended notebook execution order:

1. Dataset exploration
2. Image preprocessing
3. Data augmentation
4. CNN model training
5. Transfer learning
6. Model evaluation

---

# Reproducibility and Engineering Practices

- Fix random seeds where applicable.
- Record dataset sources and licenses.
- Maintain consistent class definitions.
- Separate training, validation, and test data.
- Prevent duplicate-image leakage.
- Apply identical preprocessing during training and inference.
- Record model configurations and hyperparameters.
- Save trained models and class mappings.
- Evaluate performance under different lighting conditions.
- Add automated tests for image processing and prediction.
- Keep large datasets and model weights out of Git when appropriate.

---

# Limitations and Responsible Use

1. **Lighting Variation:** Sunlight, shadows, and reflections can affect image appearance.
2. **Camera Quality:** Low-resolution images may hide small dust particles.
3. **Viewing Angle:** Different camera angles can change visible surface patterns.
4. **Environmental Conditions:** Moisture, mud, scratches, and other contaminants may resemble dust.
5. **Dataset Bias:** Models trained on limited environments may not generalize to other locations.
6. **Class Ambiguity:** Dust severity requires consistent annotation rules.
7. **Classification Limitations:** A visual class prediction does not directly quantify electrical power loss.

The system should be considered a visual inspection support tool. It should not replace professional solar panel inspection, electrical testing, or measured performance analysis.

---

# Future Improvements

- [ ] Collect a verified solar panel image dataset.
- [ ] Define consistent dust severity categories.
- [ ] Implement image preprocessing.
- [ ] Add data augmentation.
- [ ] Train a baseline CNN.
- [ ] Implement MobileNetV2 transfer learning.
- [ ] Compare EfficientNet and ResNet architectures.
- [ ] Evaluate class-wise precision and recall.
- [ ] Add Grad-CAM visual explanations.
- [ ] Explore YOLO-based dust detection.
- [ ] Explore U-Net-based dust segmentation.
- [ ] Estimate visible dust coverage.
- [ ] Develop a FastAPI prediction service.
- [ ] Build a React or Next.js dashboard.
- [ ] Explore drone-based solar panel inspection.
- [ ] Test model generalization across environments.
- [ ] Add experiment tracking and automated testing.

---

# References

1. [Kaggle — Solar Panel Dust Dataset Search](https://www.kaggle.com/datasets?search=solar+panel+dust)
2. [Roboflow Universe — Solar Panel Datasets](https://universe.roboflow.com/search?q=solar%20panel)
3. [TensorFlow Documentation](https://www.tensorflow.org/)
4. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
5. [OpenCV Documentation](https://docs.opencv.org/)
6. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
7. [FastAPI Documentation](https://fastapi.tiangolo.com/)

---

# Author

**Hazrat Ali**

Software Engineer | Full-Stack Developer | AI/ML Researcher

Interested in Artificial Intelligence, Computer Vision, Deep Learning, Renewable Energy Technology, and intelligent software systems.

### Connect With Me

- **GitHub:** [@Hazrat-Ali9](https://github.com/Hazrat-Ali9)
- **Portfolio:** [hazratali.dev](https://hazratali.dev/)
- **LinkedIn:** [Hazrat Ali](https://www.linkedin.com/in/hazratali9/)
- **Kaggle:** [hazratali9](https://www.kaggle.com/hazratali9)
- **LeetCode:** [Hazrat-Ali9](https://leetcode.com/u/Hazrat-Ali9/)

---

## Support the Project

If you find this project useful, consider giving the repository a ⭐.
