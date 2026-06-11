"""
Train Disease Detection Model with PlantVillage Dataset
Uses transfer learning with MobileNetV2 on 54K+ real plant disease images
"""
import os
import json
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class PlantVillageModelTrainer:
    def __init__(self, dataset_path='data/plantvillage_train'):
        self.dataset_path = dataset_path
        self.model = None
        self.class_labels = []
        self.class_indices = {}
        self.config = {
            'img_height': 224,
            'img_width': 224,
            'batch_size': 32,
            'epochs': 25,
            'validation_split': 0.2,
            'learning_rate': 0.001,
            'dropout': 0.5
        }
        print("[OK] PlantVillage Trainer initialized")
    
    def load_class_labels(self):
        """Load disease labels from PlantVillage structure"""
        print("\n[*] Loading class labels from PlantVillage dataset...")
        
        if not os.path.exists(self.dataset_path):
            print(f"[ERROR] Dataset path not found: {self.dataset_path}")
            return False
        
        all_classes = []
        for crop in os.listdir(self.dataset_path):
            crop_path = os.path.join(self.dataset_path, crop)
            if not os.path.isdir(crop_path):
                continue
            
            for disease in os.listdir(crop_path):
                disease_path = os.path.join(crop_path, disease)
                if os.path.isdir(disease_path):
                    class_name = f"{crop}_{disease}"
                    all_classes.append(class_name)
        
        self.class_labels = sorted(all_classes)
        self.class_indices = {label: idx for idx, label in enumerate(self.class_labels)}
        
        print(f"[OK] Loaded {len(self.class_labels)} disease classes:")
        for i, label in enumerate(self.class_labels[:10]):
            print(f"     {i}: {label}")
        if len(self.class_labels) > 10:
            print(f"     ... and {len(self.class_labels) - 10} more classes")
        
        return True
    
    def build_model(self):
        """Build transfer learning model with MobileNetV2"""
        print("\n[*] Building transfer learning model (MobileNetV2)...")
        
        # Load pre-trained MobileNetV2
        base_model = keras.applications.MobileNetV2(
            input_shape=(self.config['img_height'], self.config['img_width'], 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model weights
        base_model.trainable = False
        
        # Create new model
        self.model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(self.config['dropout']),
            layers.Dense(256, activation='relu'),
            layers.Dropout(self.config['dropout']),
            layers.Dense(len(self.class_labels), activation='softmax')
        ])
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("[OK] Model built successfully")
        print(f"    Output classes: {len(self.class_labels)}")
        self.model.summary()
        
        return self.model
    
    def prepare_data(self):
        """Prepare data generators for training"""
        print("\n[*] Preparing data generators...")
        
        # Training data augmentation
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
        
        # Validation data (only rescaling)
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Load training data
        train_generator = train_datagen.flow_from_directory(
            self.dataset_path,
            target_size=(self.config['img_height'], self.config['img_width']),
            batch_size=self.config['batch_size'],
            class_mode='categorical'
        )
        
        print(f"[OK] Training data loaded: {train_generator.samples} images")
        print(f"    Batch size: {self.config['batch_size']}")
        
        return train_generator
    
    def train(self, train_generator):
        """Train the model"""
        print("\n[*] Starting model training...")
        print(f"    Epochs: {self.config['epochs']}")
        print(f"    Steps per epoch: {len(train_generator)}")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='loss',
                patience=3,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='loss',
                factor=0.5,
                patience=2,
                min_lr=0.00001
            )
        ]
        
        # Train model
        history = self.model.fit(
            train_generator,
            epochs=self.config['epochs'],
            callbacks=callbacks,
            verbose=1
        )
        
        print("[OK] Model training completed")
        return history
    
    def save_model(self, output_path='models/disease_detector_plantvillage.h5'):
        """Save trained model"""
        print(f"\n[*] Saving model to {output_path}...")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.model.save(output_path)
        print(f"[OK] Model saved: {output_path}")
        
        # Save class labels
        labels_path = 'data/class_labels_plantvillage.json'
        with open(labels_path, 'w') as f:
            json.dump({
                'class_labels': self.class_labels,
                'class_indices': self.class_indices,
                'num_classes': len(self.class_labels)
            }, f, indent=2)
        print(f"[OK] Class labels saved: {labels_path}")
        
        return output_path
    
    def run_full_pipeline(self):
        """Run complete training pipeline"""
        print("\n" + "="*60)
        print("PLANTVILLAGE DISEASE DETECTION MODEL TRAINING")
        print("="*60)
        
        # Load classes
        if not self.load_class_labels():
            return False
        
        # Build model
        self.build_model()
        
        # Prepare data
        train_generator = self.prepare_data()
        
        # Train model
        self.train(train_generator)
        
        # Save model
        self.save_model()
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Model saved with {len(self.class_labels)} disease classes")
        print(f"Ready for predictions on PlantVillage diseases")
        
        return True

def main():
    """Main execution"""
    trainer = PlantVillageModelTrainer()
    trainer.run_full_pipeline()

if __name__ == "__main__":
    main()
