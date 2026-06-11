"""
Smart AgroAI - Train Disease Detection Model with PlantVillage Dataset
Uses transfer learning with MobileNetV2 on PlantVillage dataset
Handles the complete training pipeline with proper data validation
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

class PlantVillageTrainer:
    def __init__(self, dataset_path='data/plantvillage_processed'):
        """Initialize trainer with PlantVillage dataset path"""
        self.dataset_path = dataset_path
        self.model = None
        self.class_labels = []
        self.class_to_idx = {}
        self.config = {
            'img_height': 224,
            'img_width': 224,
            'batch_size': 16,  # Reduced for stability
            'epochs': 15,  # Reduced epochs for faster training
            'learning_rate': 0.001,
            'dropout': 0.4
        }
        print("\n" + "="*70)
        print("🌾 SMART AGROAI - PLANTVILLAGE MODEL TRAINER")
        print("="*70)
        print(f"[✓] Trainer initialized")
        print(f"[✓] Dataset path: {self.dataset_path}")
    
    def discover_classes(self):
        """Discover all disease classes from PlantVillage directory structure"""
        print("\n[*] Discovering PlantVillage disease classes...")
        
        if not os.path.exists(self.dataset_path):
            print(f"[✗] Dataset path not found: {self.dataset_path}")
            return False
        
        classes = set()
        total_images = 0
        
        # Walk through directory structure - ONLY look at top level
        for item in os.listdir(self.dataset_path):
            item_path = os.path.join(self.dataset_path, item)
            
            # Only process disease folders (those with ___ in the name)
            if os.path.isdir(item_path) and '___' in item:
                # Count images in this folder
                image_count = len([f for f in os.listdir(item_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                
                if image_count > 0:
                    classes.add(item)
                    total_images += image_count
        
        # Sort classes for consistent indexing
        self.class_labels = sorted(list(classes))
        self.class_to_idx = {label: idx for idx, label in enumerate(self.class_labels)}
        
        print(f"[✓] Found {len(self.class_labels)} disease classes")
        print(f"[✓] Total images available: {total_images}")
        
        # Display first 10 classes
        print("\nClasses discovered:")
        for i, class_name in enumerate(self.class_labels[:10]):
            print(f"    {i:2d}. {class_name}")
        if len(self.class_labels) > 10:
            print(f"    ... and {len(self.class_labels) - 10} more classes")
        
        return len(self.class_labels) > 0
    
    def build_model(self):
        """Build transfer learning model"""
        print("\n[*] Building MobileNetV2 transfer learning model...")
        
        # Load pre-trained MobileNetV2
        base_model = keras.applications.MobileNetV2(
            input_shape=(self.config['img_height'], self.config['img_width'], 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze early layers, unfreeze later layers for fine-tuning
        base_model.trainable = False
        
        # Build new model
        self.model = keras.Sequential([
            keras.Input(shape=(self.config['img_height'], self.config['img_width'], 3)),
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(self.config['dropout']),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(self.config['dropout']),
            layers.Dense(len(self.class_labels), activation='softmax')
        ])
        
        # Compile
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"[✓] Model built successfully")
        print(f"[✓] Output classes: {len(self.class_labels)}")
        print(f"[✓] Total parameters: {self.model.count_params():,}")
        
        return self.model
    
    def prepare_data_generators(self):
        """Prepare data generators for training"""
        print("\n[*] Preparing data generators...")
        
        # Training augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=25,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.15
        )
        
        # Validation augmentation (only rescale, no transformations)
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create custom class mapping - ONLY use discovered classes
        class_mapping = {class_name: idx for idx, class_name in enumerate(self.class_labels)}
        
        print(f"[*] Using {len(self.class_labels)} classes for training")
        print(f"[*] Class mapping: {list(class_mapping.keys())[:5]}...")
        
        # Create training data generator with strict class mapping
        train_generator = train_datagen.flow_from_directory(
            self.dataset_path,
            target_size=(self.config['img_height'], self.config['img_width']),
            batch_size=self.config['batch_size'],
            class_mode='categorical',
            classes=class_mapping,  # CRITICAL: Only use discovered classes
            subset='training',
            shuffle=True
        )
        
        # Create validation data generator with strict class mapping
        val_generator = val_datagen.flow_from_directory(
            self.dataset_path,
            target_size=(self.config['img_height'], self.config['img_width']),
            batch_size=self.config['batch_size'],
            class_mode='categorical',
            classes=class_mapping,  # CRITICAL: Only use discovered classes
            subset='validation',
            shuffle=False
        )
        
        # Verify class counts match
        num_classes_generator = len(train_generator.class_indices)
        num_classes_model = len(self.class_labels)
        
        if num_classes_generator != num_classes_model:
            print(f"[✗] CLASS MISMATCH ERROR!")
            print(f"    - Model expects: {num_classes_model} classes")
            print(f"    - Generator found: {num_classes_generator} classes")
            print(f"    - This will cause shape mismatch during training!")
            return None, None
        
        print(f"[✓] Training samples: {train_generator.samples}")
        print(f"[✓] Validation samples: {val_generator.samples}")
        print(f"[✓] Classes in generator: {num_classes_generator} (matches model output)")
        print(f"[✓] Batch size: {self.config['batch_size']}")
        
        return train_generator, val_generator
    
    def train(self, train_gen, val_gen):
        """Train the model"""
        print("\n[*] Starting training...")
        print(f"[*] Configuration:")
        print(f"    - Epochs: {self.config['epochs']}")
        print(f"    - Learning rate: {self.config['learning_rate']}")
        print(f"    - Batch size: {self.config['batch_size']}")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'models/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=0
            )
        ]
        
        # Train
        history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=self.config['epochs'],
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n[✓] Training completed!")
        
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
            
            # Check if data generators were created successfully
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
    trainer = PlantVillageTrainer()
    success = trainer.run_pipeline()
    return 0 if success else 1

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
