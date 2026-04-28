# ==============================
# evaluation.py  (IMPROVED VERSION)
# Full metrics for journal paper
# ==============================

from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve)
import numpy as np
import matplotlib.pyplot as plt

def evaluate_model(model, test_ds):
    """
    Full evaluation with all metrics needed for the paper:
    Accuracy, Precision, Recall, F1, ROC-AUC,
    Sensitivity, Specificity, Confusion Matrix
    """
    print("\n⏳ Running predictions on test set...")
    probs = model.predict(test_ds).flatten()
    preds = (probs >= 0.5).astype(int)
    y_true = test_ds.classes

    print("\n" + "="*55)
    print("           CLASSIFICATION REPORT")
    print("="*55)
    print(classification_report(
        y_true, preds,
        target_names=list(test_ds.class_indices.keys()),
        zero_division=0
    ))

    # Confusion Matrix
    cm = confusion_matrix(y_true, preds)
    print("Confusion Matrix:")
    labels = list(test_ds.class_indices.keys())
    print(f"               Pred:{labels[0]}  Pred:{labels[1]}")
    print(f"  True:{labels[0]}     {cm[0][0]}          {cm[0][1]}")
    print(f"  True:{labels[1]}     {cm[1][0]}          {cm[1][1]}")

    # Detailed metrics
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy    = (tp + tn) / (tp + tn + fp + fn)
    precision   = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1          = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0

    try:
        auc = roc_auc_score(y_true, probs)
    except:
        auc = 0.0

    print("\n" + "="*55)
    print("           SUMMARY METRICS (FOR PAPER)")
    print("="*55)
    print(f"  Accuracy     : {accuracy*100:.2f}%")
    print(f"  Precision    : {precision*100:.2f}%")
    print(f"  Recall/Sensitivity : {sensitivity*100:.2f}%")
    print(f"  Specificity  : {specificity*100:.2f}%")
    print(f"  F1-Score     : {f1*100:.2f}%")
    print(f"  ROC-AUC      : {auc:.4f}")
    print("="*55)

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_true, probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC Curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve — Lung Cancer CNN')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=150)
    plt.show()
    print("✅ ROC curve saved as roc_curve.png")