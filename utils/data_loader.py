# ==============================
# data_loader.py  (IMPROVED VERSION)
# Gentler augmentation for small dataset
# ==============================

from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data(data_dir, img_size=(224, 224), batch_size=16):
    """
    Loads train/val/test datasets with gentle augmentation.
    Batch size reduced to 16 — better for small datasets.

    Expected folder structure:
    dataset/
      ├── train/  ├── benign/  └── malignant/
      ├── val/    ├── benign/  └── malignant/
      └── test/   ├── benign/  └── malignant/
    """

    # Gentle augmentation — don't over-distort small medical dataset
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.85, 1.15],
        fill_mode='nearest'
    )

    val_test_datagen = ImageDataGenerator(rescale=1./255)

    train_ds = train_datagen.flow_from_directory(
        directory=f"{data_dir}/train",
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True,
        seed=42
    )

    val_ds = val_test_datagen.flow_from_directory(
        directory=f"{data_dir}/val",
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )

    test_ds = val_test_datagen.flow_from_directory(
        directory=f"{data_dir}/test",
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False   # Must be False for evaluation
    )

    print("✅ Data loaded successfully!")
    print(f"   Train : {train_ds.samples} images")
    print(f"   Val   : {val_ds.samples} images")
    print(f"   Test  : {test_ds.samples} images")
    print(f"   Classes: {train_ds.class_indices}")

    return train_ds, val_ds, test_ds