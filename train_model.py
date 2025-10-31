# ==============================
# train_model.py
# Lung Cancer Detection using CNN
# ==============================

import os
import numpy as np
from utils.data_loader import load_data
from models.cnn_model import build_cnn_model
from utils.visualization import plot_training_history
from utils.evaluation import evaluate_model
from sklearn.utils import class_weight

# ------------------------------
# 1. Define paths
# ------------------------------
data_dir = 'dataset'
model_path = 'lung_cancer_cnn_model.h5'

# ------------------------------
# 2. Load data
# ------------------------------
print("📂 Loading datasets...")
train_ds, val_ds, test_ds = load_data(data_dir)

# ✅ Print class mapping to verify label order
print("\n🔍 Class indices (label mapping):", train_ds.class_indices)
print("➡️  This determines how predictions are interpreted in predict.py\n")

# ------------------------------
# 3. Compute class weights (for balanced learning)
# ------------------------------
print("📊 Calculating class weights to handle imbalance...")
class_labels = train_ds.classes
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(class_labels),
    y=class_labels
)
class_weights = dict(enumerate(class_weights))
print(f"✅ Computed Class Weights: {class_weights}")

# ------------------------------
# 4. Build the CNN Model
# ------------------------------
print("\n🧠 Building CNN model...")
model = build_cnn_model()
model.summary()

# ------------------------------
# 5. Train the Model
# ------------------------------
print("\n🚀 Starting training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    class_weight=class_weights
)
print("✅ Training completed successfully!")

# ------------------------------
# 6. Evaluate the Model
# ------------------------------
print("\n📈 Evaluating model on test data...")
evaluate_model(model, test_ds)

# ------------------------------
# 7. Plot Training History
# ------------------------------
print("\n📊 Plotting training history...")
plot_training_history(history)

# ------------------------------
# 8. Save the Trained Model
# ------------------------------
print("\n💾 Saving model...")
model.save(model_path)
print(f"✅ Model saved successfully at: {os.path.abspath(model_path)}")

print("\n🎯 Training pipeline completed — model ready for deployment!")
