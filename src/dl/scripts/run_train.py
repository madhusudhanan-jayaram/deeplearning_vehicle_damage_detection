import numpy as np
import os

from dl.data.loader import load_dataset
from dl.models.mobilenet import build_model
from dl.models.train import train_model
from dl.models.evaluate import evaluate_model


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "training")
VAL_DIR = os.path.join(BASE_DIR, "dataset", "validation")
MODEL_DIR = os.path.join(BASE_DIR, "models")
CATEGORIES = ["00-damage", "01-whole"]

print("Current working directory:", os.getcwd())
print("Training Directory Absolute Path:", TRAIN_DIR)
print("Validation Directory Absolute Path:", VAL_DIR)
print("Model Directory Absolute Path:", MODEL_DIR)


print("Stage 1: Preprocess - Loading and preprocessing images from disk.")
data_train, labels_train = load_dataset(TRAIN_DIR, CATEGORIES, "Training")
data_val, labels_val = load_dataset(VAL_DIR, CATEGORIES, "Validation")

print("Stage 2: Concatenate - Combining training and validation data.")
data = np.concatenate([data_train, data_val])
labels = np.concatenate([labels_train, labels_val])

print("Stage 3: Model Build - Building the MobileNetV2 model.")
model = build_model()
model.summary()

print("Stage 4: Train - Training the model.")
model, history = train_model(model, data, labels)

print("Stage 5: Evaluate - Evaluating the model.")
#evaluate_model(model, data_val, labels_val, CATEGORIES)


print("Stage 6: Save - Saving the trained model.")
model.save(os.path.join(MODEL_DIR, "MobileNet_Car_detection.h5"))