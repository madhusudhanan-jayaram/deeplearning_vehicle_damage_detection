from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os
import numpy as np

def load_dataset(root_dir, categories, datasetType):
    """
    Loads images from the specified directory, converts them to arrays,
    and preprocesses them so the machine learning model can understand and learn from them.

    Preprocessing steps:
    - Resize images to 224x224 pixels (what MobileNetV2 expects)
    - Convert images to numerical arrays
    - Normalize pixel values using MobileNetV2's preprocess_input
    """
    data = []
    labels = []

    for category in categories:
        path = os.path.join(root_dir, category)
        for filename in os.listdir(path):
            img = load_img(os.path.join(path, filename), target_size=(224, 224))
            img = img_to_array(img)
            img = preprocess_input(img)
            data.append(img)
            labels.append(category)
    
    print(f"Loaded {len(data)} images from {len(categories)} categories for the {datasetType} dataset.")
    print("Note: Images are converted to arrays of numbers and preprocessed so the machine learning model can understand and learn from them.")
    print("Preprocessing includes resizing, converting to arrays, and normalizing pixel values for MobileNetV2.")
    return np.array(data), np.array(labels)
