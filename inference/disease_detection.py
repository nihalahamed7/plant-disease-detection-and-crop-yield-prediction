"""
MODULE 1: PLANT DISEASE DETECTION
==================================
Detects plant diseases from leaf images using Transfer Learning (MobileNetV2).

Features:
- Pre-trained model on ImageNet weights
- Custom fine-tuning for plant disease classification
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
    """
    
    def __init__(self, model_name="MobileNetV2", num_classes=38, input_size=(224, 224)):
        """
        Initialize the Plant Disease Detector.
        
        Args:
            model_name (str): Pre-trained model name. Options: 'MobileNetV2', 'ResNet50', 'EfficientNetB0'
            num_classes (int): Number of disease classes
            input_size (tuple): Input image size (height, width)
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.input_size = input_size
        self.model = None
        self.label_encoder = LabelEncoder()
        
        # Initialize default class labels
        self.class_labels = self._load_class_labels()
        
        # Load PlantVillage info for detailed disease mapping
        self.plantvillage_info = self._load_plantvillage_info()
        
        logger.info(f"Initializing PlantDiseaseDetector with {model_name}")
    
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
        """Load disease class labels from PlantVillage config file."""
        # Try PlantVillage labels first (newly trained model)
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
        
        # Fallback to old config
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
        
        # Fallback to default labels
        return {i: f"Disease_{i}" for i in range(self.num_classes)}
    
    def build_model(self):
        """
        Build transfer learning model with fine-tuning capabilities.
        
        Architecture:
        1. Pre-trained base model (frozen initially)
        2. Global Average Pooling
        3. Dense layers with Dropout for regularization
        4. Output layer with Softmax for multi-class classification
        """
        
        if not TENSORFLOW_AVAILABLE:
            raise ImportError(
                "TensorFlow is required for disease detection.\n"
                "Install it with: pip install tensorflow --default-timeout=1000"
            )
        
        # Load pre-trained base model
        if self.model_name == "MobileNetV2":
            base_model = MobileNetV2(
                input_shape=(*self.input_size, 3),
                include_top=False,
                weights="imagenet"
            )
        elif self.model_name == "ResNet50":
            base_model = ResNet50(
                input_shape=(*self.input_size, 3),
                include_top=False,
                weights="imagenet"
            )
        elif self.model_name == "EfficientNetB0":
            base_model = EfficientNetB0(
                input_shape=(*self.input_size, 3),
                include_top=False,
                weights="imagenet"
            )
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        # Freeze base model weights (transfer learning)
        base_model.trainable = False
        
        # Build custom top layers
        model = models.Sequential([
            layers.Input(shape=(*self.input_size, 3)),
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        self.model = model
        logger.info(f"Model built successfully with {self.num_classes} output classes")
        return model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model with optimizer and loss function.
        
        Args:
            learning_rate (float): Learning rate for Adam optimizer
        """
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        logger.info(f"Model compiled with learning rate: {learning_rate}")
    
    def prepare_data(self, train_dir, val_dir=None, batch_size=32, augment=True):
        """
        Prepare training data with augmentation and normalization.
        
        Args:
            train_dir (str): Path to training images directory
            val_dir (str): Path to validation images directory
            batch_size (int): Batch size for training
            augment (bool): Whether to apply data augmentation
        
        Returns:
            train_generator, val_generator: Keras data generators
        """
        
        # Training data augmentation
        if augment:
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
        else:
            train_datagen = ImageDataGenerator(rescale=1./255)
        
        # Validation data (no augmentation, only normalization)
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Load training data
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.input_size,
            batch_size=batch_size,
            class_mode='categorical'
        )
        
        # Load validation data if provided
        val_generator = None
        if val_dir and os.path.exists(val_dir):
            val_generator = val_datagen.flow_from_directory(
                val_dir,
                target_size=self.input_size,
                batch_size=batch_size,
                class_mode='categorical'
            )
        
        # Store class labels as index -> label mapping
        # Keras' class_indices is label -> index; invert it to match prediction argmax indices
        self.class_labels = {idx: label for label, idx in train_generator.class_indices.items()}
        logger.info(f"Data prepared: {len(train_generator.class_indices)} classes found")
        
        return train_generator, val_generator
    
    def train(self, train_generator, val_generator=None, epochs=50, callbacks=None):
        """
        Train the model with callbacks for optimization.
        
        Args:
            train_generator: Training data generator
            val_generator: Validation data generator
            epochs (int): Number of training epochs
            callbacks (list): Keras callbacks (e.g., EarlyStopping, ReduceLROnPlateau)
        
        Returns:
            history: Training history object
        """
        
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        history = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs,
            callbacks=callbacks or [],
            verbose=1
        )
        
        logger.info(f"Training completed for {epochs} epochs")
        return history
    
    def predict(self, image_path, return_top_k=3):
        """
        Predict disease for a single leaf image.
        
        Args:
            image_path (str): Path to leaf image
            return_top_k (int): Return top K predictions
        
        Returns:
            dict: {
                'disease': str,
                'crop': str,
                'confidence': float,
                'severity': str,
                'top_predictions': list of (disease, confidence, crop)
            }
        """
        
        # Load and preprocess image
        img = load_img(image_path, target_size=self.input_size)
        img_array = img_to_array(img) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = self.model.predict(img_batch, verbose=0)[0]
        
        # Get top K predictions
        top_indices = np.argsort(predictions)[-return_top_k:][::-1]
        top_predictions = []
        
        for idx in top_indices:
            disease_name = self.class_labels.get(idx, f"Disease_{idx}")
            confidence = float(predictions[idx])
            
            # Extract crop name from disease_name (format: "Crop___Disease")
            crop_name = "Unknown"
            if isinstance(disease_name, str) and "___" in disease_name:
                crop_name = disease_name.split("___")[0].replace("_", " ")
            
            top_predictions.append((disease_name, confidence, crop_name))
        
        # Determine severity based on confidence
        max_confidence = predictions.max()
        if max_confidence > 0.85:
            severity = "High"
        elif max_confidence > 0.70:
            severity = "Medium"
        else:
            severity = "Low"
        
        # Extract crop from top prediction
        top_disease = top_predictions[0][0]
        top_crop = top_predictions[0][2]
        
        result = {
            "disease": top_disease,
            "crop": top_crop,
            "confidence": top_predictions[0][1],
            "severity": severity,
            "top_predictions": top_predictions
        }
        
        logger.info(f"Prediction: {result['crop']} - {result['disease']} with confidence {result['confidence']:.2f}")
        return result
    
    def save_model(self, save_path):
        """
        Save trained model to disk.
        
        Args:
            save_path (str): Path to save model
        """
        self.model.save(save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, load_path=None):
        """
        Load pre-trained model from disk.
        
        Args:
            load_path (str|None): Path to load model. If None, uses default PlantVillage path.
        """
        # Prefer PlantVillage-trained model, then generic fallback
        if load_path is None:
            pv_path = Path(__file__).parent.parent / "models" / "disease_detector_plantvillage.h5"
            fallback_path = Path(__file__).parent.parent / "models" / "disease_detector_model.h5"
            if pv_path.exists():
                load_path = str(pv_path)
            elif fallback_path.exists():
                load_path = str(fallback_path)
            else:
                raise FileNotFoundError(
                    "No model file found. Expected either models/disease_detector_plantvillage.h5 "
                    "or models/disease_detector_model.h5"
                )
        self.model = keras.models.load_model(load_path)
        logger.info(f"Model loaded from {load_path}")

        # Try to load a sidecar labels file next to the model (e.g., disease_detector_model.labels.json)
        model_path = Path(load_path)
        sidecar = model_path.with_name(model_path.stem + ".labels.json")
        loaded_labels = None
        try:
            if sidecar.exists():
                with open(sidecar, 'r') as f:
                    data = json.load(f)
                if isinstance(data, dict) and 'class_labels' in data:
                    class_labels_list = data['class_labels']
                elif isinstance(data, list):
                    class_labels_list = data
                else:
                    class_labels_list = None
                if class_labels_list:
                    loaded_labels = {i: lbl for i, lbl in enumerate(class_labels_list)}
                    logger.info(f"Loaded class labels from {sidecar}")
        except Exception as e:
            logger.warning(f"Failed to load sidecar labels: {e}")

        # Validate label count against model output units
        try:
            output_units = int(self.model.output_shape[-1])
            current_count = len(self.class_labels) if isinstance(self.class_labels, dict) else 0
            if loaded_labels and len(loaded_labels) == output_units:
                self.class_labels = loaded_labels
            elif current_count != output_units:
                logger.warning(
                    f"Mismatch between model outputs ({output_units}) and labels count ({current_count}). "
                    f"Using generic labels to avoid misalignment."
                )
                self.class_labels = {i: f"Disease_{i}" for i in range(output_units)}
        except Exception as e:
            logger.warning(f"Could not validate labels vs model outputs: {e}")
    
    def evaluate(self, test_generator):
        """
        Evaluate model on test dataset.
        
        Args:
            test_generator: Test data generator
        
        Returns:
            dict: Evaluation metrics (loss, accuracy, precision, recall)
        """
        
        results = self.model.evaluate(test_generator, verbose=1)
        metrics = {
            "loss": results[0],
            "accuracy": results[1],
            "precision": results[2] if len(results) > 2 else None,
            "recall": results[3] if len(results) > 3 else None,
        }
        
        logger.info(f"Evaluation Results: {metrics}")
        return metrics


# ============================================================================
# EXAMPLE USAGE
# ============================================================================
def example_disease_detection():
    """
    Example: Train a plant disease detection model
    """
    print("\n" + "="*80)
    print("PLANT DISEASE DETECTION - EXAMPLE USAGE")
    print("="*80)
    
    # Initialize detector
    detector = PlantDiseaseDetector(
        model_name="MobileNetV2",
        num_classes=38,
        input_size=(224, 224)
    )
    
    # Build model
    detector.build_model()
    print(f"\nModel Summary:")
    detector.model.summary()
    
    # Compile
    detector.compile_model(learning_rate=0.001)
    
    print("\nModel built and compiled successfully!")
    print("Next steps:")
    print("1. Prepare training data in directory structure")
    print("2. Call prepare_data() to load images")
    print("3. Call train() to start training")
    print("4. Use predict() for inference on new images")


if __name__ == "__main__":
    example_disease_detection()
