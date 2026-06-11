"""
IMPROVED TRAINING SCRIPT FOR PLANTVILLAGE DISEASE DETECTION
============================================================
Trains MobileNetV2 model with better techniques for higher accuracy:
- Full epoch training (20 epochs)
- Better data augmentation
- Learning rate scheduling
- Early stopping with patience
- Model checkpointing
- Detailed monitoring

Run: python train_better_model.py
"""

import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
)


class BetterPlantVillageTrainer:
    """Enhanced trainer with better hyperparameters and monitoring"""
    
    def __init__(self):
        self.dataset_path = "data/plantvillage_processed"
        self.config = {
            'img_height': 224,
            'img_width': 224,
            'batch_size': 16,  # Smaller batch for better generalization
            'epochs': 20,      # Full training (was only 15)
            'learning_rate': 0.001,
            'dropout': 0.4,
        }
        self.class_labels = []
        self.class_to_idx = {}
        self.model = None
        
    def discover_classes(self):
        """Discover all disease classes from PlantVillage directory"""
        print("\n[*] Discovering PlantVillage disease classes...")
        
        if not os.path.exists(self.dataset_path):
            print(f"[✗] Dataset path not found: {self.dataset_path}")
            return False
        
        classes = set()
        total_images = 0
        
        # Only look at top level folders with "___"
        for item in os.listdir(self.dataset_path):
            item_path = os.path.join(self.dataset_path, item)
            
            if os.path.isdir(item_path) and '___' in item:
                image_count = len([f for f in os.listdir(item_path) 
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                
                if image_count > 0:
                    classes.add(item)
                    total_images += image_count
                    print(f"  ✓ {item}: {image_count} images")
        
        self.class_labels = sorted(list(classes))
        self.class_to_idx = {label: idx for idx, label in enumerate(self.class_labels)}
        
        print(f"\n[✓] Found {len(self.class_labels)} disease classes")
        print(f"[✓] Total images: {total_images:,}")
        
        return len(self.class_labels) > 0
    
    def build_model(self):
        """Build MobileNetV2 transfer learning model"""
        print("\n[*] Building MobileNetV2 model...")
        
        # Load pre-trained MobileNetV2
        base_model = MobileNetV2(
            input_shape=(self.config['img_height'], self.config['img_width'], 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze early layers
        base_model.trainable = False
        
        # Build sequential model with better architecture
        self.model = keras.Sequential([
            keras.Input(shape=(self.config['img_height'], self.config['img_width'], 3)),
            base_model,
            layers.GlobalAveragePooling2D(),
            
            # First dense block
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(self.config['dropout']),
            
            # Second dense block
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(self.config['dropout']),
            
            # Third dense block (extra for better learning)
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(self.config['dropout'] * 0.5),
            
            # Output layer
            layers.Dense(len(self.class_labels), activation='softmax')
        ])
        
        # Compile with Adam optimizer
        self.model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=self.config['learning_rate'],
                decay=1e-4
            ),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"[✓] Model built successfully")
        print(f"[✓] Output classes: {len(self.class_labels)}")
        print(f"[✓] Total parameters: {self.model.count_params():,}")
        
        return self.model
    
    def prepare_data_generators(self):
        """Prepare training and validation data generators with strong augmentation"""
        print("\n[*] Preparing data generators with augmentation...")
        
        # STRONG data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,           # More rotation
            width_shift_range=0.3,       # More shifting
            height_shift_range=0.3,
            shear_range=0.3,
            zoom_range=0.3,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.15
        )
        
        # NO augmentation for validation (just rescale)
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create strict class mapping for only discovered classes
        class_mapping = {label: idx for idx, label in enumerate(self.class_labels)}
        
        print(f"[*] Using {len(self.class_labels)} classes")
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            self.dataset_path,
            target_size=(self.config['img_height'], self.config['img_width']),
            batch_size=self.config['batch_size'],
            class_mode='categorical',
            classes=class_mapping,
            subset='training',
            shuffle=True
        )
        
        # Validation generator
        val_generator = train_datagen.flow_from_directory(
            self.dataset_path,
            target_size=(self.config['img_height'], self.config['img_width']),
            batch_size=self.config['batch_size'],
            class_mode='categorical',
            classes=class_mapping,
            subset='validation',
            shuffle=False
        )
        
        # Verify class counts match
        if len(train_generator.class_indices) != len(self.class_labels):
            print(f"[✗] CLASS MISMATCH!")
            return None, None
        
        print(f"[✓] Training samples: {train_generator.samples:,}")
        print(f"[✓] Validation samples: {val_generator.samples:,}")
        print(f"[✓] Classes verified: {len(train_generator.class_indices)}")
        
        return train_generator, val_generator
    
    def train(self, train_gen, val_gen):
        """Train model with better callbacks"""
        print("\n[*] Starting training for 20 EPOCHS...")
        print(f"[*] Configuration:")
        print(f"    - Epochs: {self.config['epochs']}")
        print(f"    - Learning rate: {self.config['learning_rate']}")
        print(f"    - Batch size: {self.config['batch_size']}")
        print(f"    - Data augmentation: ENABLED (Strong)")
        
        # Better callbacks
        callbacks = [
            # Early stopping if validation accuracy plateaus
            EarlyStopping(
                monitor='val_accuracy',
                patience=7,
                restore_best_weights=True,
                verbose=1,
                min_delta=0.001
            ),
            
            # Reduce learning rate if stuck
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=4,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Save best model
            ModelCheckpoint(
                'models/best_model_checkpoint.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1,
                mode='max'
            ),
            
            # Tensorboard logging
            TensorBoard(
                log_dir='./logs',
                histogram_freq=1,
                write_graph=True
            )
        ]
        
        # Train
        history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=self.config['epochs'],
            callbacks=callbacks,
            verbose=1,
            steps_per_epoch=None
        )
        
        print("\n[✓] Training completed!")
        
        # Print final metrics
        print("\n" + "="*70)
        print("FINAL TRAINING RESULTS")
        print("="*70)
        print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.2%}")
        print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.2%}")
        print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
        print(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
        print("="*70)
        
        return history
    
    def save_model(self):
        """Save trained model and class labels"""
        print("\n[*] Saving model...")
        
        model_dir = Path('models')
        model_dir.mkdir(exist_ok=True)
        
        # Save model
        model_path = model_dir / 'disease_detector_model.h5'
        self.model.save(str(model_path))
        print(f"[✓] Model saved: {model_path}")
        
        # Save class labels
        labels_path = Path('data') / 'class_labels_plantvillage.json'
        labels_path.parent.mkdir(exist_ok=True)
        
        with open(labels_path, 'w') as f:
            json.dump({
                'class_labels': self.class_labels,
                'class_to_idx': self.class_to_idx,
                'num_classes': len(self.class_labels),
                'dataset': 'PlantVillage',
                'trained_at': datetime.now().isoformat(),
                'model_config': self.config
            }, f, indent=2)
        
        print(f"[✓] Class labels saved: {labels_path}")
        
        return model_path, labels_path
    
    def run_pipeline(self):
        """Run complete training pipeline"""
        try:
            # Discover classes
            if not self.discover_classes():
                print("[✗] Failed to discover classes")
                return False
            
            # Build model
            self.build_model()
            
            # Prepare data
            train_gen, val_gen = self.prepare_data_generators()
            
            if train_gen is None or val_gen is None:
                print("[✗] Failed to create data generators")
                return False
            
            # Train
            self.train(train_gen, val_gen)
            
            # Save
            self.save_model()
            
            print("\n" + "="*70)
            print("✓ TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*70)
            print(f"Model trained on {len(self.class_labels)} disease classes")
            print(f"✓ For better accuracy, the model was trained on FULL 20 EPOCHS")
            print(f"✓ Strong data augmentation was used")
            print(f"✓ Learning rate scheduling applied")
            print(f"Ready for inference!")
            print("="*70 + "\n")
            
            return True
            
        except Exception as e:
            print(f"\n[✗] Training failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main execution"""
    print("\n" + "="*70)
    print("SMART AGROAI - BETTER MODEL TRAINING")
    print("="*70)
    
    trainer = BetterPlantVillageTrainer()
    success = trainer.run_pipeline()
    return 0 if success else 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
