"""
Quick setup: Initialize disease detection model
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import tensorflow as tf
import logging

from config import DISEASE_DETECTION_CONFIG
from inference.disease_detection import PlantDiseaseDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_disease_detector():
    """Initialize and save disease detection model."""
    
    print("\n" + "="*80)
    print("DISEASE DETECTION MODEL SETUP")
    print("="*80)
    
    print("\n[OK] Initializing detector...")
    detector = PlantDiseaseDetector(
        model_name=DISEASE_DETECTION_CONFIG["pretrained_model"],
        num_classes=DISEASE_DETECTION_CONFIG["num_classes"],
        input_size=DISEASE_DETECTION_CONFIG["image_size"]
    )
    
    print("[OK] Building model...")
    detector.build_model()
    
    print("[OK] Compiling...")
    detector.compile_model(learning_rate=DISEASE_DETECTION_CONFIG["learning_rate"])
    
    print("\nModel Summary:")
    detector.model.summary()
    
    print("\n[OK] Saving model...")
    model_path = Path("models") / "disease_detector_model.h5"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    detector.model.save(str(model_path))
    print(f"[OK] Saved to: {model_path}")
    
    print("\n" + "="*80)
    print("[SUCCESS] Disease Detector Ready!")
    print("="*80)
    print("\nRun: streamlit run app/streamlit_app.py")
    print("="*80 + "\n")
    
    return True


if __name__ == "__main__":
    try:
        setup_disease_detector()
        sys.exit(0)
    except Exception as e:
        logger.error(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
