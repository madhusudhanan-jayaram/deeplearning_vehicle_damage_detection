from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.models import Model

def build_model():
    # The base model: MobileNetV2
    # This is like using a smart LEGO base that already knows how to look at pictures and find patterns.
    # It was trained on millions of images and helps us understand car images.
    base = MobileNetV2(weights="imagenet", include_top=False,
                       input_tensor=Input(shape=(224, 224, 3)))

    # Custom layers (the "head"): This is where we add our own special pieces on top of the base.
    # These layers help the model learn to tell if a car is damaged or whole, which is our special task.
    x = base.output
    x = MaxPooling2D(pool_size=(7, 7))(x)      # Makes the information smaller and easier to handle
    x = Flatten()(x)                           # Turns the info into a long list of numbers
    x = Dense(128, activation="relu")(x)       # Helps the model learn about our specific problem
    x = Dropout(0.5)(x)                        # Helps the model not get stuck on the training data
    x = Dense(2, activation="softmax")(x)      # Decides: "Is this a damaged car or a whole car?"

    # Combine the base and the custom head into one model
    model = Model(inputs=base.input, outputs=x)

    # Freeze the base model layers so only our custom layers will be trained
    for layer in base.layers:
        layer.trainable = False

    return model