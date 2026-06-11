"""
Quick Training Script for PlantVillage Dataset
Trains model and saves for predictions
"""
import os
import json
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import warnings
warnings.filterwarnings('ignore')

def count_classes_in_directory(dataset_path):
    """Count classes in training directory"""
    classes = set()
    for item in os.listdir(dataset_path):
        item_path = os.path.join(dataset_path, item)
        if os.path.isdir(item_path):
            for subitem in os.listdir(item_path):
                subitem_path = os.path.join(item_path, subitem)
                if os.path.isdir(subitem_path):
                    classes.add(subitem)
    return list(sorted(classes))

def train_plantvillage_model():
    """Train model on PlantVillage dataset"""
    
    # Paths
    train_path = 'data/plantvillage/PlantVillage-Dataset'
    model_save_path = 'models/disease_detector_model.h5'
    
    # Check if dataset exists
    if not os.path.exists(train_path):
        print(f"[ERROR] Dataset not found at {train_path}")
        print("[INFO] Using pre-trained model instead")
        return False
    
    print("\n" + "="*60)
    print("PLANTVILLAGE DATASET MODEL TRAINING")
    print("="*60)
    
    # Count classes
    print("\n[*] Scanning PlantVillage dataset...")
    classes = count_classes_in_directory(train_path)
    num_classes = len(classes)
    
    print(f"[OK] Found {num_classes} disease classes:")
    for i, cls in enumerate(classes[:10]):
        print(f"     {i}: {cls}")
    if len(classes) > 10:
        print(f"     ... and {len(classes)-10} more")
    
    # Configuration
    img_height, img_width = 224, 224
    batch_size = 32
    epochs = 15
    
    print(f"\n[*] Building MobileNetV2 model with {num_classes} classes...")
    
    # Build model
    base_model = keras.applications.MobileNetV2(
        input_shape=(img_height, img_width, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False
    
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("[OK] Model built successfully")
    print(f"    Total parameters: {model.count_params():,}")
    
    # Data generators
    print("\n[*] Preparing data generators...")
    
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
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        train_path,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical'
    )
    
    num_samples = train_generator.samples
    steps_per_epoch = num_samples // batch_size
    
    print(f"[OK] Training data loaded: {num_samples} images")
    print(f"    Classes: {train_generator.num_classes}")
    print(f"    Batch size: {batch_size}")
    print(f"    Steps per epoch: {steps_per_epoch}")
    
    # Train model
    print(f"\n[*] Starting model training...")
    print(f"    Epochs: {epochs}")
    print(f"    Total steps: {steps_per_epoch * epochs}")
    
    history = model.fit(
        train_generator,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        verbose=1
    )
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model.save(model_save_path)
    print(f"\n[OK] Model saved to {model_save_path}")
    
    # Save class mapping
    class_mapping = {i: cls for i, cls in enumerate(train_generator.class_indices.items())}
    with open('data/plantvillage_classes.json', 'w') as f:
        json.dump({
            'classes': list(train_generator.class_indices.keys()),
            'num_classes': num_classes,
            'classes_dict': {v: k for k, v in train_generator.class_indices.items()}
        }, f, indent=2)
    print(f"[OK] Class mapping saved to data/plantvillage_classes.json")
    
    # Print summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
    print(f"Model saved: {model_save_path}")
    print("="*60 + "\n")
    
    return True

if __name__ == "__main__":
    train_plantvillage_model()
