import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

from sklearn.preprocessing import LabelBinarizer

def evaluate_model(model, data_val, labels_val, categories):
    print("Stage 5: Evaluate - Encoding validation labels.")
    lb_val = LabelBinarizer()
    labels_val_encoded = lb_val.fit_transform(labels_val)

    print("Stage 5: Evaluate - Evaluating the model on the validation set.")
    loss, acc = model.evaluate(data_val, labels_val_encoded, verbose=2)
    print(f"Validation Loss: {loss:.4f}")
    print(f"Validation Accuracy: {acc:.4f}")

    # Confusion Matrix and Classification Report
    print("Stage 5: Evaluate - Generating confusion matrix and classification report.")
    y_pred = model.predict(data_val)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(labels_val_encoded, axis=1)

    cm = confusion_matrix(y_true, y_pred_classes)
    print("Confusion Matrix:")
    print(cm)

    print("Classification Report:")
    print(classification_report(y_true, y_pred_classes, target_names=categories))