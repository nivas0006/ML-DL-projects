# Indian Sign Language Recognition
# Install dependencies: pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn pyttsx3 ipywidgets Pillow

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import io
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from IPython.display import display
import ipywidgets as widgets
from PIL import Image
import pyttsx3

# ─── Initialize Text-to-Speech ───────────────────────────────────────────────

engine = pyttsx3.init()
engine.setProperty('rate', 150)  # Speed of speech

# ─── Dataset Path ─────────────────────────────────────────────────────────────

dataset_path = r"C:\Users\user\Downloads\Indian Sign Language\Dataset"

# ─── 1. Image Count and Class Distribution ───────────────────────────────────

class_names = sorted(os.listdir(dataset_path))
image_count = {}
total_images = 0

for cls in class_names:
    cls_path = os.path.join(dataset_path, cls)
    count = len(os.listdir(cls_path))
    image_count[cls] = count
    total_images += count

print("Total Images:", total_images)
print("Number of Classes:", len(class_names))

df = pd.DataFrame(list(image_count.items()), columns=["Class", "Count"])
print(df)

## Class Distribution Graph
plt.figure(figsize=(12, 6))
sns.barplot(x="Class", y="Count", data=df)
plt.xticks(rotation=90)
plt.title("Class Distribution")
plt.show()

# ─── 2. Sample Image Visualization ───────────────────────────────────────────

plt.figure(figsize=(18, 15))
num_classes = len(class_names)
cols = 6
rows = (num_classes + cols - 1) // cols  # Auto row calculation

for i, cls in enumerate(class_names):
    folder = os.path.join(dataset_path, cls)
    img_path = os.path.join(folder, os.listdir(folder)[0])
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(rows, cols, i + 1)
    plt.imshow(img)
    plt.title(cls)
    plt.axis("off")

plt.suptitle("Sample Images", fontsize=20)
plt.tight_layout()
plt.show()

# ─── 3. Image Dimension Analysis ─────────────────────────────────────────────

heights = []
widths = []

for cls in class_names:
    cls_path = os.path.join(dataset_path, cls)
    for img_name in os.listdir(cls_path):
        img_path = os.path.join(cls_path, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            h, w, _ = img.shape
            heights.append(h)
            widths.append(w)

print("Average Height:", int(np.mean(heights)))
print("Average Width:", int(np.mean(widths)))

# ─── 4. Data Preprocessing ───────────────────────────────────────────────────

IMG_SIZE = 64
BATCH_SIZE = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

class_names = list(train_generator.class_indices.keys())

# ─── 5. Build CNN Model ───────────────────────────────────────────────────────

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─── 6. Train Model ───────────────────────────────────────────────────────────

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=3
)

## Accuracy Graph
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Model Accuracy")
plt.show()

# ─── 7. Model Evaluation ─────────────────────────────────────────────────────

val_generator.reset()
predictions = model.predict(val_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = val_generator.classes

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

print("Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# ─── 8. Upload Image & Predict with Text-to-Speech ───────────────────────────

uploader = widgets.FileUpload(
    accept='image/*',
    multiple=False
)
display(uploader)

if uploader.value:
    uploaded_file = uploader.value[0]
    image_bytes = uploaded_file['content']
    img = Image.open(io.BytesIO(image_bytes))
    img = np.array(img)

    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized / 255.0
    img_reshaped = np.reshape(img_normalized, (1, IMG_SIZE, IMG_SIZE, 3))

    prediction = model.predict(img_reshaped)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)
    predicted_letter = class_names[class_index]

    plt.imshow(img)
    plt.title(f"Predicted: {predicted_letter}\nConfidence: {confidence:.2f}")
    plt.axis("off")
    plt.show()

    print("Predicted Letter:", predicted_letter)
    print("Confidence:", confidence)

    # Text-to-Speech output
    engine.say(predicted_letter)
    engine.runAndWait()
