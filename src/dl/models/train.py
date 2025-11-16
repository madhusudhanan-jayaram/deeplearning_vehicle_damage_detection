from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

def train_model(model, data, labels, epochs=50, bs=64):
    """
    This function trains your model to recognize patterns in your images.

    Steps:
    1. Label Encoding: Converts your labels (like "damage" or "whole") into numbers the model can use.
    2. Train/Test Split: Splits your data into training and test sets.
    3. Data Augmentation: Randomly changes the training images (rotates, flips, zooms, etc.) so the model learns better.
    4. Compile the Model: Sets up how the model will learn (loss function, optimizer, and metrics).
    5. Train the Model: Actually teaches the model using your data, for a number of rounds (epochs).
    6. Return: Gives you back the trained model and the training history.
    """

    print("Stage 4: Train - Encoding labels.")
    lb = LabelBinarizer()
    labels = to_categorical(lb.fit_transform(labels))
    print(f"[DEBUG] LabelBinarizer classes_: {lb.classes_}")

    print("Stage 4: Train - Splitting data into training and test sets.")
    trainX, testX, trainY, testY = train_test_split(
        data, labels, test_size=0.20, stratify=labels, random_state=42)

    print("Stage 4: Train - Setting up data augmentation.")
    aug = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    print("Stage 4: Train - Compiling the model.")
    model.compile(
        loss="binary_crossentropy",
        optimizer=Adam(learning_rate=1e-5),  # Updated argument name for compatibility
        metrics=["accuracy"]
    )
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    print("Stage 4: Train - Training the model.")
    history = model.fit(
        aug.flow(trainX, trainY, batch_size=bs),
        steps_per_epoch=len(trainX) // bs,
        validation_data=(testX, testY),
        validation_steps=len(testX) // bs,
        epochs=epochs,
        callbacks=[early_stop]
    )

    print("Stage 4: Train - Training complete.")
    return model, history