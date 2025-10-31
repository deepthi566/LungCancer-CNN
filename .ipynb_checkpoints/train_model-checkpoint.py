from utils.data_loader import load_data
from models.cnn_model import build_cnn_model
from utils.visualization import plot_training_history
from utils.evaluation import evaluate_model
import os

# Define paths
data_dir = 'dataset'
model_path = 'lung_cancer_cnn_model.h5'

# Load data
train_ds, val_ds, test_ds = load_data(data_dir)

# Build and train model
model = build_cnn_model()
history = model.fit(train_ds, validation_data=val_ds, epochs=20)

# Evaluate model
evaluate_model(model, test_ds)

# Plot training results
plot_training_history(history)

# Save model
model.save(model_path)
print(f"✅ Model saved at: {model_path}")
