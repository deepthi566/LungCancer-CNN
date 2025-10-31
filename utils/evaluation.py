from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def evaluate_model(model, test_ds):
    preds = model.predict(test_ds)
    preds = np.round(preds).astype(int).flatten()
    y_true = test_ds.classes

    print("\nClassification Report:")
    print(classification_report(y_true, preds, target_names=list(test_ds.class_indices.keys())))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, preds))
