# ==============================
# cnn_model.py  (TRANSFER LEARNING VERSION)
# Uses MobileNetV2 pretrained on ImageNet
# Much better for small medical datasets!
# ==============================

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.optimizers import Adam

def build_cnn_model(input_shape=(224, 224, 3)):
    """
    Transfer Learning model using MobileNetV2.
    Pretrained on ImageNet — works great with small datasets like ours (495 images).
    """

    # Load MobileNetV2 without the top classification layer
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,       # Remove ImageNet classifier
        weights='imagenet'       # Use pretrained weights
    )

    # Freeze base model — don't retrain pretrained layers
    base_model.trainable = False

    # Add our own classifier on top
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(1, activation='sigmoid')(x)  # Binary: benign or malignant

    model = Model(inputs=base_model.input, outputs=output)

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    print("✅ Transfer Learning (MobileNetV2) model built successfully!")
    return model