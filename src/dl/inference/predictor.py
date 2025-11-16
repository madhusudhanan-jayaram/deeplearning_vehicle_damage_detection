
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np

def predict(model, img_path):
    img = load_img(img_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = preprocess_input(img_array)
    img_batch = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_batch)[0]
    # Adjust index mapping based on LabelBinarizer class order
    # If lb.classes_ is ['not_damaged', 'damaged'], then pred[0]=not_damaged, pred[1]=damaged
    return {
        "damage_probability": float(pred[0]),
        "no_damage_probability": float(pred[1]),
        "final_prediction": "not_damaged" if pred[1] > pred[0] else "damaged"
    }
