from keras.models import load_model
from dl.inference.predictor import predict

model = load_model("dl/models/MobileNet_Car_detection.h5")
output = predict(model, "dl/dataset/validation/01-whole/0001.jpg")

# Example for damage class
output_damage = predict(model, "dl/dataset/training/00-damage/0001.JPEG")

print("First image: " + str(output) + " Second image: " + str(output_damage))