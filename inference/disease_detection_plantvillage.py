"""
MODULE 1: PLANT DISEASE DETECTION (Enhanced for PlantVillage)
==============================================================
Detects plant diseases from leaf images using Transfer Learning (MobileNetV2).
Now supports PlantVillage dataset with 54K+ real disease images.

Features:
- Pre-trained model on ImageNet weights
- Custom fine-tuning for plant disease classification
- PlantVillage dataset integration (14 crops, 38 diseases)
- Returns: Plant name, Disease name, Severity, Confidence score

Author: Smart AgroAI Team
Last Modified: January 2026
"""

import os
import numpy as np
import json
from pathlib import Path
import logging

# Try importing TensorFlow, but continue if not available
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2, ResNet50, EfficientNetB0
    from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None
    keras = None

from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PlantDiseaseDetector:
    """
    Transfer Learning model for plant disease detection.
    
    Supports multiple pre-trained architectures:
    - MobileNetV2 (lightweight, suitable for mobile/edge deployment)
    - ResNet50 (more accurate but heavier)
    - EfficientNetB0 (optimal efficiency-accuracy tradeoff)
    
    Now integrated with PlantVillage dataset:
    - 54,306+ images
    - 14 crop types
    - 38 disease classes
    """
    
    def __init__(self, model_name="MobileNetV2", num_classes=38, input_size=(224, 224), use_plantvillage=True):
        """
        Initialize the Plant Disease Detector.
        
        Args:
            model_name (str): Pre-trained model name. Options: 'MobileNetV2', 'ResNet50', 'EfficientNetB0'
            num_classes (int): Number of disease classes
            input_size (tuple): Input image size (height, width)
            use_plantvillage (bool): Use PlantVillage dataset labels if available
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.input_size = input_size
        self.use_plantvillage = use_plantvillage
        self.model = None
        self.label_encoder = LabelEncoder()
        
        # Initialize class labels (PlantVillage or default)
        self.class_labels = self._load_class_labels()
        self.plantvillage_info = self._load_plantvillage_info()
        
        logger.info(f"Initializing PlantDiseaseDetector with {model_name}")
        logger.info(f"Using PlantVillage dataset: {use_plantvillage}")
        logger.info(f"Loaded {len(self.class_labels)} disease classes")
    
    def _load_plantvillage_info(self):
        """Load PlantVillage dataset information and disease mapping."""
        try:
            config_path = Path(__file__).parent.parent / "data" / "disease_config_plantvillage.json"
            if config_path.exists():
                with open(config_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load PlantVillage info: {e}")
        return None
    
    def _load_class_labels(self):
        """Load disease class labels from config file (PlantVillage or default)."""
        # Try PlantVillage labels first if enabled
        if self.use_plantvillage:
            try:
                labels_path = Path(__file__).parent.parent / "data" / "class_labels_plantvillage.json"
                if labels_path.exists():
                    with open(labels_path, 'r') as f:
                        data = json.load(f)
                        class_labels = data.get('class_labels', [])
                        # Create mapping: index -> disease name
                        labels = {i: label for i, label in enumerate(class_labels)}
                        logger.info(f"Loaded {len(labels)} PlantVillage disease classes")
                        return labels
            except Exception as e:
                logger.warning(f"Could not load PlantVillage labels: {e}")
        
        # Fallback to disease_config.json
        try:
            config_path = Path(__file__).parent.parent / "data" / "disease_config.json"
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    # Flatten all disease classes into a single list
                    diseases = []
                    for crop_diseases in config.get("diseases", {}).values():
                        diseases.extend(crop_diseases)
                    # Create mapping: index -> disease name
                    labels = {i: disease for i, disease in enumerate(diseases)}
                    # Pad with generic labels if needed
                    while len(labels) < self.num_classes:
                        labels[len(labels)] = f"Disease_{len(labels)}"
                    return labels
        except Exception as e:
            logger.warning(f"Could not load disease config: {e}")
        
        # Ultimate fallback to default labels
        return {i: f"Disease_{i}" for i in range(self.num_classes)}
    
    def build_model(self):
        """
        Build transfer learning model with fine-tuning capabilities.
        
        Architecture:
        1. Pre-trained base model (frozen initially)
        2. Global Average Pooling
        3. Dense layers with dropout
        4. Output softmax layer with num_classes units
        
        Returns:
            keras.Model: Compiled model ready for training
        """
        if not TENSORFLOW_AVAILABLE:
            logger.error("TensorFlow not available")
            return None
        
        logger.info(f"Building {self.model_name} model with {self.num_classes} classes...")
        
        # Select base model
        if self.model_name == "MobileNetV2":
            base_model = MobileNetV2(
                input_shape=(*self.input_size, 3),
                include_top=False,
                weights='imagenet'
            )
        elif self.model_name == "ResNet50":
            base_model = ResNet50(
                input_shape=(*self.input_size, 3),
                include_top=False,
                weights='imagenet'
            )
        elif self.model_name == "EfficientNetB0":
            base_model = EfficientNetB0(
                input_shape=(*self.input_size, 3),
                include_top=False,
                weights='imagenet'
            )
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        # Freeze base model weights
        base_model.trainable = False
        
        # Build custom head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        self.model = model
        logger.info("Model built successfully")
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model.
        
        Args:
            learning_rate (float): Learning rate for optimizer
        """
        if self.model is None:
            self.build_model()
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Model compiled with learning rate: {learning_rate}")
    
    def train(self, train_data_path, epochs=10, batch_size=32, validation_split=0.2):
        """
        Train the model on disease dataset.
        
        Args:
            train_data_path (str): Path to training data (organized in subdirectories by disease)
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            validation_split (float): Fraction of data to use for validation
        
        Returns:
            keras.callbacks.History: Training history
        """
        if not TENSORFLOW_AVAILABLE:
            logger.error("TensorFlow not available for training")
            return None
        
        if self.model is None:
            self.compile_model()
        
        logger.info(f"Training on data from: {train_data_path}")
        
        # Data augmentation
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
            train_data_path,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical'
        )
        
        # Update class labels from generator
        self.class_labels = {i: name for name, i in train_generator.class_indices.items()}
        
        # Train
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_split=validation_split,
            verbose=1
        )
        
        logger.info("Training completed")
        
        return history
    
    def predict(self, image_path, confidence_threshold=0.5):
        """
        Predict disease from leaf image.
        
        Args:
            image_path (str): Path to leaf image
            confidence_threshold (float): Minimum confidence for prediction
        
        Returns:
            dict: Prediction results with disease name, confidence, and recommendations
        """
        if not TENSORFLOW_AVAILABLE:
            return {
                'error': 'TensorFlow not available',
                'status': 'failed'
            }
        
        if self.model is None:
            logger.warning("Model not loaded. Loading from file...")
            self.load_model()
            if self.model is None:
                return {
                    'error': 'Model could not be loaded',
                    'status': 'failed'
                }
        
        try:
            # Load and preprocess image
            img = load_img(image_path, target_size=self.input_size)
            img_array = img_to_array(img) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)
            
            # Make prediction
            predictions = self.model.predict(img_batch, verbose=0)
            pred_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][pred_class_idx])
            
            # Get disease name
            disease_name = self.class_labels.get(pred_class_idx, f"Unknown_Disease_{pred_class_idx}")
            
            # Get PlantVillage info if available
            crop_name = "Unknown"
            disease_info = {}
            
            if self.plantvillage_info and isinstance(disease_name, str):
                for crop, diseases in self.plantvillage_info.get("crops", {}).items():
                    if disease_name in diseases.get("diseases", {}):
                        crop_name = crop
                        disease_info = diseases["diseases"].get(disease_name, {})
                        break
            
            # Extract crop name from disease_name if in format "Crop_Disease"
            if "_" in disease_name:
                crop_name, disease_clean = disease_name.rsplit("_", 1)
            else:
                disease_clean = disease_name
            
            result = {
                'status': 'success',
                'crop': crop_name,
                'disease': disease_clean,
                'full_disease_name': disease_name,
                'confidence': confidence,
                'threshold_met': confidence >= confidence_threshold,
                'disease_info': disease_info,
                'all_predictions': {
                    self.class_labels.get(i, f"Disease_{i}"): float(predictions[0][i])
                    for i in range(len(predictions[0]))
                }
            }
            
            logger.info(f"Prediction: {disease_name} ({confidence:.2%})")
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                'error': str(e),
                'status': 'failed'
            }
    
    def evaluate(self, test_data_path, batch_size=32):
        """
        Evaluate model on test dataset.
        
        Args:
            test_data_path (str): Path to test data
            batch_size (int): Batch size for evaluation
        
        Returns:
            tuple: (loss, accuracy)
        """
        if not TENSORFLOW_AVAILABLE or self.model is None:
            return None, None
        
        logger.info(f"Evaluating on test data from: {test_data_path}")
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        test_generator = test_datagen.flow_from_directory(
            test_data_path,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical'
        )
        
        loss, accuracy = self.model.evaluate(test_generator)
        
        logger.info(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
        
        return loss, accuracy
    
    def save_model(self, model_path='models/disease_detector_model.h5'):
        """
        Save trained model to file.
        
        Args:
            model_path (str): Path to save model
        """
        if self.model is None:
            logger.error("No model to save")
            return
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.model.save(model_path)
        logger.info(f"Model saved to: {model_path}")
    
    def load_model(self, model_path='models/disease_detector_model.h5'):
        """
        Load pre-trained model from file.
        
        Args:
            model_path (str): Path to model file
        """
        if not TENSORFLOW_AVAILABLE:
            logger.error("TensorFlow not available")
            return
        
        if not os.path.exists(model_path):
            logger.warning(f"Model file not found: {model_path}")
            return
        
        try:
            self.model = keras.models.load_model(model_path)
            logger.info(f"Model loaded from: {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")


# Example usage
if __name__ == "__main__":
    detector = PlantDiseaseDetector(use_plantvillage=True)
    detector.build_model()
    print(f"Initialized detector with {len(detector.class_labels)} disease classes")
    print(f"Classes: {list(detector.class_labels.values())[:5]}...")
