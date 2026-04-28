# ==============================
# train_model.py  (FIXED PHASE 2)
# ==============================

import os
import numpy as np
from utils.data_loader import load_data
from models.cnn_model import build_cnn_model
from utils.visualization import plot_training_history
from utils.evaluation import evaluate_model
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# ------------------------------
# 1. Paths
# ------------------------------
data_dir = 'dataset'
best_model_path = 'best_model.keras'
final_model_path = 'lung_cancer_cnn_model.keras'

# ------------------------------
# 2. Load Data
# ------------------------------
print("📂 Loading datasets...")
train_ds, val_ds, test_ds = load_data(data_dir)
print(f"\n🔍 Class indices: {train_ds.class_indices}")

# ------------------------------
# 3. Class Weights
# ------------------------------
print("\n📊 Computing class weights...")
labels = train_ds.classes
weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weights_dict = {0: weights[0] * 3.0, 1: weights[1]}
print(f"✅ Class weights: {class_weights_dict}")

# ------------------------------
# 4. Build Model
# ------------------------------
print("\n🧠 Building MobileNetV2 Transfer Learning model...")
model = build_cnn_model()

# ------------------------------
# 5. Callbacks helper
# ------------------------------
def get_callbacks(model_path):
    return [
        EarlyStopping(monitor='val_loss', patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                         patience=3, min_lr=1e-8, verbose=1),
        ModelCheckpoint(model_path, monitor='val_accuracy',
                        save_best_only=True, verbose=1)
    ]

# ------------------------------
# 6. Phase 1: Train top layers only
# ------------------------------
print("\n🚀 PHASE 1: Training top classifier layers...")
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    class_weight=class_weights_dict,
    callbacks=get_callbacks(best_model_path)
)
print("✅ Phase 1 complete!")

# ------------------------------
# 7. Evaluate after Phase 1
#    (Phase 1 alone gave us 100% val accuracy - already excellent!)
# ------------------------------
print("\n📈 Evaluating on test set after Phase 1...")
evaluate_model(model, test_ds)

# ------------------------------
# 8. Phase 2: Fine-tune base model
#    ✅ FIX: Find MobileNetV2 layer by name correctly
# ------------------------------
print("\n🔧 PHASE 2: Fine-tuning last 30 layers of MobileNetV2...")

# Find the MobileNetV2 base model layer by name
mobilenet_layer = None
for layer in model.layers:
    if 'mobilenetv2' in layer.name.lower():
        mobilenet_layer = layer
        break

if mobilenet_layer is not None:
    mobilenet_layer.trainable = True
    # Freeze all layers EXCEPT the last 30
    for layer in mobilenet_layer.layers[:-30]:
        layer.trainable = False
    trainable_count = sum(1 for l in mobilenet_layer.layers if l.trainable)
    print(f"✅ Fine-tuning {trainable_count} layers of {mobilenet_layer.name}")
else:
    print("⚠️  MobileNetV2 layer not found — running Phase 2 on full model")
    for layer in model.layers[:-5]:
        layer.trainable = False

# Recompile with very low learning rate for fine-tuning
model.compile(
    optimizer=Adam(learning_rate=0.000005),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    class_weight=class_weights_dict,
    callbacks=get_callbacks(final_model_path)
)
print("✅ Phase 2 fine-tuning complete!")

# ------------------------------
# 9. Final Evaluation
# ------------------------------
print("\n📈 FINAL Evaluation on test set...")
evaluate_model(model, test_ds)

# ------------------------------
# 10. Plot
# ------------------------------
print("\n📊 Plotting Phase 2 training history...")
plot_training_history(history2)

# ------------------------------
# 11. Save
# ------------------------------
model.save(final_model_path)
print(f"\n✅ Final model saved: {os.path.abspath(final_model_path)}")
print("\n🎯 ALL DONE! Copy the Classification Report above and share it.")