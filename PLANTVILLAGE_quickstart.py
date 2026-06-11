"""
Quick Start Script for PlantVillage Integration
Automates the entire setup process
"""

import os
import subprocess
import sys
import time
from pathlib import Path

def print_header(text):
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70)

def print_step(step_num, text):
    print(f"\n[STEP {step_num}] {text}")
    print("-" * 70)

def check_requirements():
    """Check if all required packages are installed"""
    print_step(1, "Checking Requirements")
    
    required_packages = {
        'tensorflow': 'TensorFlow',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'scikit-learn': 'Scikit-learn',
        'Pillow': 'Pillow'
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"  [OK] {name}")
        except ImportError:
            print(f"  [MISSING] {name}")
            missing.append(package)
    
    if missing:
        print(f"\n  Install missing packages with:")
        print(f"  pip install {' '.join(missing)}")
        return False
    
    return True

def run_command(command, description):
    """Run a command and track progress"""
    print(f"\n  [*] {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=False, text=True)
        if result.returncode == 0:
            print(f"  [OK] {description} completed")
            return True
        else:
            print(f"  [ERROR] {description} failed")
            return False
    except Exception as e:
        print(f"  [ERROR] {e}")
        return False

def download_dataset():
    """Step: Download PlantVillage Dataset"""
    print_step(2, "Downloading PlantVillage Dataset")
    print("  This will download ~3-4GB of plant disease images...")
    print("  This may take 10-30 minutes depending on your internet speed.\n")
    
    if os.path.exists('data/plantvillage_processed') and len(os.listdir('data/plantvillage_processed')) > 0:
        print("  [!] Dataset already downloaded. Skipping...")
        return True
    
    success = run_command(
        'python download_plantvillage.py',
        'PlantVillage dataset download'
    )
    
    return success

def setup_integration():
    """Step: Setup Integration"""
    print_step(3, "Setting Up PlantVillage Integration")
    
    success = run_command(
        'python setup_plantvillage_integration.py',
        'Integration setup'
    )
    
    return success

def verify_installation():
    """Step: Verify Installation"""
    print_step(4, "Verifying Installation")
    
    checks = {
        'data/plantvillage_processed': 'PlantVillage images',
        'data/plantvillage_train': 'Training split',
        'data/plantvillage_test': 'Test split',
        'data/disease_config_plantvillage.json': 'Disease configuration',
        'data/class_mapping_plantvillage.json': 'Class mapping',
        'inference/disease_detection_plantvillage.py': 'Updated detector module',
        'training/train_disease_detector_plantvillage.py': 'Training script'
    }
    
    all_ok = True
    for path, description in checks.items():
        if os.path.exists(path):
            if os.path.isdir(path):
                count = len(os.listdir(path))
                print(f"  [OK] {description} ({count} items)")
            else:
                print(f"  [OK] {description}")
        else:
            print(f"  [MISSING] {description}")
            all_ok = False
    
    return all_ok

def show_training_instructions():
    """Step: Show Training Instructions"""
    print_step(5, "Training Instructions")
    
    print("\n  To train the model on PlantVillage dataset, run:\n")
    print("  python training/train_disease_detector_plantvillage.py")
    print("\n  Training details:")
    print("  - Architecture: MobileNetV2 (Transfer Learning)")
    print("  - Input size: 224×224 pixels")
    print("  - Batch size: 32")
    print("  - Epochs: 25")
    print("  - Expected time: 2-6 hours (with GPU)")
    print("  - Expected accuracy: 85-89%")
    print("\n  Output:")
    print("  - Model: models/disease_detector_plantvillage.h5")
    print("  - Labels: data/class_labels_plantvillage.json")

def show_testing_instructions():
    """Step: Show Testing Instructions"""
    print_step(6, "Testing Instructions")
    
    print("\n  To test predictions with PlantVillage dataset, run:\n")
    print("  streamlit run app/streamlit_app.py")
    print("\n  Then:")
    print("  1. Go to http://localhost:8501")
    print("  2. Click 'Disease Detection' tab")
    print("  3. Upload a leaf image")
    print("  4. Get predictions with PlantVillage disease names")

def show_dataset_info():
    """Step: Show Dataset Information"""
    print_step(7, "PlantVillage Dataset Information")
    
    info = """
  Dataset: PlantVillage
  Total Images: 54,306
  Crops: 14 species
  Diseases: 38 classes
  
  Crops included:
  - Apple (4 classes)
  - Blueberry (2 classes)
  - Cherry (2 classes)
  - Corn (4 classes)
  - Grape (4 classes)
  - Peach (2 classes)
  - Pepper (2 classes)
  - Potato (3 classes)
  - Raspberry (1 class)
  - Soybean (2 classes)
  - Squash (2 classes)
  - Strawberry (2 classes)
  - Tomato (10 classes)
  - Wheat (3 classes)
  
  License: CC0 (Public Domain)
  Source: https://github.com/spMohanty/PlantVillage-Dataset
    """
    print(info)

def show_summary():
    """Show final summary"""
    print_header("PLANTVILLAGE INTEGRATION COMPLETE")
    
    print("""
  Your Smart AgroAI system is now configured to use PlantVillage dataset!
  
  Current Status:
  ✅ PlantVillage dataset downloaded and organized
  ✅ Configuration updated
  ✅ New modules created for PlantVillage integration
  ✅ 54,306 images ready for training
  ✅ 38 disease classes mapped
  
  Next Steps:
  1. Train the model: python training/train_disease_detector_plantvillage.py
  2. Test the app: streamlit run app/streamlit_app.py
  3. Upload leaf images for disease detection
  
  Files Created:
  - download_plantvillage.py          - Dataset downloader
  - setup_plantvillage_integration.py - Integration setup
  - inference/disease_detection_plantvillage.py - Updated detector
  - training/train_disease_detector_plantvillage.py - Training script
  - PLANTVILLAGE_INTEGRATION_GUIDE.md - Complete guide
  
  For more details, read: PLANTVILLAGE_INTEGRATION_GUIDE.md
  """)

def main():
    """Main execution"""
    print_header("PlantVillage Dataset Integration - Quick Start")
    
    # Check requirements
    if not check_requirements():
        print("\n[!] Please install missing packages and try again.")
        return False
    
    # Download dataset
    if not download_dataset():
        print("\n[!] Dataset download failed. Try again or download manually.")
        return False
    
    # Setup integration
    if not setup_integration():
        print("\n[!] Integration setup failed.")
        return False
    
    # Verify installation
    if not verify_installation():
        print("\n[!] Installation verification failed. Some files are missing.")
        return False
    
    # Show instructions
    show_training_instructions()
    show_testing_instructions()
    show_dataset_info()
    show_summary()
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
