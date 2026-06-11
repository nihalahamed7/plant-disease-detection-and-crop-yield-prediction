"""
Configuration Management for Smart AgroAI Project
===================================================
Centralized configuration for all modules, models, and parameters.
Suitable for different environments: Development, Testing, Production.

Author: Smart AgroAI Team
Last Modified: January 2026
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT DIRECTORIES
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.absolute()
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
TRAINING_DIR = PROJECT_ROOT / "training"
INFERENCE_DIR = PROJECT_ROOT / "inference"
APP_DIR = PROJECT_ROOT / "app"
UTILS_DIR = PROJECT_ROOT / "utils"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, TRAINING_DIR, INFERENCE_DIR, APP_DIR, UTILS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# MODULE 1: PLANT DISEASE DETECTION
# ============================================================================
DISEASE_DETECTION_CONFIG = {
    "model_type": "transfer_learning",  # Options: 'cnn', 'transfer_learning'
    "pretrained_model": "MobileNetV2",  # Options: 'MobileNetV2', 'ResNet50', 'EfficientNetB0'
    "image_size": (224, 224),
    "input_channels": 3,
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 0.001,
    "num_classes": 21,  # Updated: Trained on 21 PlantVillage disease classes
    "test_split": 0.2,
    "validation_split": 0.1,
    "augmentation_enabled": True,
    "confidence_threshold": 0.7,
    "model_save_path": MODELS_DIR / "disease_detection_model.h5",
    "weights_path": MODELS_DIR / "disease_detection_weights.h5",
}

# ============================================================================
# MODULE 2: CROP YIELD PREDICTION
# ============================================================================
YIELD_PREDICTION_CONFIG = {
    "model_type": "xgboost",  # Options: 'linear', 'random_forest', 'xgboost', 'lstm'
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.1,
    "test_split": 0.2,
    "validation_split": 0.1,
    "random_state": 42,
    "feature_scaling": "standardscaler",  # Options: 'standardscaler', 'minmaxscaler'
    "model_save_path": MODELS_DIR / "yield_prediction_model.pkl",
    "features": [
        "crop_type",
        "soil_nitrogen",
        "soil_phosphorus",
        "soil_potassium",
        "soil_ph",
        "rainfall",
        "temperature",
        "humidity",
        "historical_yield",
    ],
    "target": "yield_kg_per_hectare",
    "risk_thresholds": {
        "low": (0.8, 1.0),  # 80-100% of average
        "medium": (0.6, 0.8),  # 60-80%
        "high": (0.0, 0.6),  # Below 60%
    },
}

# ============================================================================
# MODULE 3: RECOMMENDATION ENGINE
# ============================================================================
RECOMMENDATION_CONFIG = {
    "fertilizer_recommendations": {
        "nitrogen_deficiency": "Apply nitrogen-rich fertilizers (Urea, Ammonium Nitrate)",
        "phosphorus_deficiency": "Apply phosphorus fertilizers (Superphosphate, DAP)",
        "potassium_deficiency": "Apply potassium fertilizers (Potassium Chloride, Sulfate)",
        "low_ph": "Apply lime to raise pH",
        "high_ph": "Apply sulfur to lower pH",
    },
    "disease_control_measures": {
        "fungal": ["Apply fungicide", "Improve drainage", "Remove infected leaves"],
        "bacterial": ["Remove infected plants", "Apply copper fungicide", "Avoid overhead watering"],
        "viral": ["Remove infected plants", "Control vectors", "Use resistant varieties"],
    },
    "irrigation_recommendations": {
        "low_rainfall": "Increase irrigation frequency",
        "high_rainfall": "Ensure proper drainage",
        "optimal": "Maintain regular watering schedule",
    },
}

# ============================================================================
# TRAINING PARAMETERS
# ============================================================================
TRAINING_CONFIG = {
    "optimizer": "adam",
    "loss_function": "categorical_crossentropy",  # For disease detection
    "metrics": ["accuracy", "precision", "recall"],
    "early_stopping_patience": 10,
    "reduce_lr_patience": 5,
    "checkpoint_save_path": TRAINING_DIR / "checkpoints",
    "logs_path": TRAINING_DIR / "logs",
    "verbose": 1,
    "epochs": 10,  # Number of training epochs
    "batch_size": 16,  # Batch size for training
    "validation_split": 0.2,  # 20% for validation
    "data_augmentation": True,  # Enable data augmentation
}

# Create checkpoint and logs directories
TRAINING_CONFIG["checkpoint_save_path"].mkdir(parents=True, exist_ok=True)
TRAINING_CONFIG["logs_path"].mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATA PATHS
# ============================================================================
DATA_PATHS = {
    "raw_images": DATA_DIR / "raw_images",
    "processed_images": DATA_DIR / "processed_images",
    "datasets": DATA_DIR / "datasets",
    "splits": DATA_DIR / "splits",  # Train, test, validation splits
    "augmented": DATA_DIR / "augmented",
    "yield_data": DATA_DIR / "yield_data.csv",
    "disease_config": DATA_DIR / "disease_config.json",
}

# Create data subdirectories (only directories, not files)
directory_paths = [
    DATA_DIR / "raw_images",
    DATA_DIR / "processed_images",
    DATA_DIR / "datasets",
    DATA_DIR / "splits",
    DATA_DIR / "augmented",
]
for path in directory_paths:
    path.mkdir(parents=True, exist_ok=True)

# ============================================================================
# INFERENCE SETTINGS
# ============================================================================
INFERENCE_CONFIG = {
    "device": "gpu",  # Options: 'gpu', 'cpu'
    "batch_inference": True,
    "max_batch_size": 64,
    "return_top_k_predictions": 3,
}

# ============================================================================
# STREAMLIT APP SETTINGS
# ============================================================================
STREAMLIT_CONFIG = {
    "page_title": "Smart AgroAI - Crop Intelligence System",
    "page_icon": "🌾",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
LOGGING_CONFIG = {
    "level": "INFO",  # Options: 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": PROJECT_ROOT / "logs" / "agroai.log",
}

# Create logs directory
LOGGING_CONFIG["log_file"].parent.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATABASE CONFIGURATION (Optional: Firebase or MySQL)
# ============================================================================
DATABASE_CONFIG = {
    "type": "mysql",  # Options: 'mysql', 'firebase', 'sqlite'
    "host": "localhost",
    "user": "agroai_user",
    "password": "agroai_password",
    "database": "agroai_db",
    "port": 3306,
}

# ============================================================================
# EVALUATION METRICS (Thresholds for Academic Evaluation)
# ============================================================================
EVALUATION_THRESHOLDS = {
    "disease_detection": {
        "accuracy_min": 0.85,  # Minimum 85% accuracy expected
        "precision_min": 0.80,
        "recall_min": 0.80,
        "f1_min": 0.80,
    },
    "yield_prediction": {
        "r2_min": 0.75,  # Minimum R² for good fit
        "rmse_max": 500,  # kg/hectare
        "mae_max": 400,  # kg/hectare
    },
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def get_config(module_name):
    """
    Retrieve configuration for a specific module.
    
    Args:
        module_name (str): Name of the module ('disease_detection', 'yield_prediction', etc.)
    
    Returns:
        dict: Configuration dictionary for the module
    """
    configs = {
        "disease_detection": DISEASE_DETECTION_CONFIG,
        "yield_prediction": YIELD_PREDICTION_CONFIG,
        "recommendation": RECOMMENDATION_CONFIG,
        "training": TRAINING_CONFIG,
        "inference": INFERENCE_CONFIG,
    }
    return configs.get(module_name, {})


def print_config():
    """Print all configurations for debugging purposes."""
    print("\n" + "=" * 80)
    print("SMART AGROAI - CONFIGURATION SUMMARY")
    print("=" * 80)
    print(f"\nProject Root: {PROJECT_ROOT}")
    print(f"Models Directory: {MODELS_DIR}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"\nDisease Detection Model: {DISEASE_DETECTION_CONFIG['pretrained_model']}")
    print(f"Yield Prediction Model: {YIELD_PREDICTION_CONFIG['model_type'].upper()}")
    print(f"Image Size: {DISEASE_DETECTION_CONFIG['image_size']}")
    print(f"Number of Disease Classes: {DISEASE_DETECTION_CONFIG['num_classes']}")

# PlantVillage Dataset Configuration
PLANTVILLAGE_CONFIG = {
    'dataset_name': 'PlantVillage',
    'dataset_source': 'https://github.com/spMohanty/PlantVillage-Dataset',
    'total_images': 54306,
    'crops': [
        'Apple', 'Blueberry', 'Cherry', 'Corn', 'Grape', 
        'Peach', 'Pepper', 'Potato', 'Raspberry', 'Soybean', 
        'Squash', 'Strawberry', 'Tomato', 'Wheat'
    ],
    'diseases_per_crop': {
        'Apple': ['Apple_scab', 'Black_rot', 'Cedar_apple_rust', 'Healthy'],
        'Blueberry': ['Blueberry_blueberry_scorch_virus', 'Healthy'],
        'Cherry': ['Powdery_mildew', 'Healthy'],
        'Corn': ['Cercospora_leaf_spot_Gray_leaf_spot', 'Common_rust', 'Healthy', 'Northern_Leaf_Blight'],
        'Grape': ['Black_rot', 'Esca_Black_Measles', 'Healthy', 'Leaf_blight_Isariopsis_Leaf_Spot'],
        'Peach': ['Bacterial_spot', 'Healthy'],
        'Pepper': ['Bacterial_spot', 'Healthy'],
        'Potato': ['Early_blight', 'Healthy', 'Late_blight'],
        'Raspberry': ['Healthy'],
        'Soybean': ['Frogeye_leaf_spot', 'Healthy'],
        'Squash': ['Powdery_mildew', 'Healthy'],
        'Strawberry': ['Healthy', 'Leaf_scorch'],
        'Tomato': ['Bacterial_spot', 'Early_blight', 'Healthy', 'Late_blight', 
                   'Leaf_Mold', 'Septoria_leaf_spot', 'Spider_mites_Two_spotted_spider_mite', 
                   'Target_Spot', 'Tomato_Yellow_Leaf_Curl_Virus', 'Tomato_mosaic_virus'],
        'Wheat': ['Healthy', 'Septoria', 'Stripe_rust']
    },
    'data_paths': {
        'raw': 'data/plantvillage_processed/',
        'train': 'data/plantvillage_train/',
        'test': 'data/plantvillage_test/',
        'config': 'data/disease_config_plantvillage.json',
        'class_mapping': 'data/class_mapping_plantvillage.json',
        'class_labels': 'data/class_labels_plantvillage.json'
    },
    'model_config': {
        'architecture': 'MobileNetV2',
        'input_size': (224, 224),
        'batch_size': 32,
        'epochs': 25,
        'validation_split': 0.2,
        'learning_rate': 0.001,
        'dropout': 0.5
    },
    'total_classes': 38,
    'training_scripts': [
        'training/train_disease_detector_plantvillage.py'
    ]
}

# Update TRAINING_CONFIG to use PlantVillage
TRAINING_CONFIG.update({
    'model_source': 'PlantVillage',
    'dataset_path': PLANTVILLAGE_CONFIG['data_paths']['train'],
    'test_path': PLANTVILLAGE_CONFIG['data_paths']['test'],
    'num_classes': PLANTVILLAGE_CONFIG['total_classes'],
    'batch_size': PLANTVILLAGE_CONFIG['model_config']['batch_size'],
    'epochs': PLANTVILLAGE_CONFIG['model_config']['epochs'],
    'learning_rate': PLANTVILLAGE_CONFIG['model_config']['learning_rate']
})

if __name__ == "__main__":
    print_config()
