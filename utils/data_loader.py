from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data(data_dir, img_size=(224, 224), batch_size=32):
    """
    Loads train, validation, and test datasets from the given directory structure:
    dataset/
      ├── train/
      │   ├── benign/
      │   └── malignant/
      ├── val/
      │   ├── benign/
      │   └── malignant/
      └── test/
          ├── benign/
          └── malignant/
    """

    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_ds = train_datagen.flow_from_directory(
        directory=f"{data_dir}/train",
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary'
    )

    val_ds = val_datagen.flow_from_directory(
        directory=f"{data_dir}/val",
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary'
    )

    test_ds = test_datagen.flow_from_directory(
        directory=f"{data_dir}/test",
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )

    print("✅ Data successfully loaded with augmentation!")
    print(f"📂 Class indices: {train_ds.class_indices}")

    return train_ds, val_ds, test_ds