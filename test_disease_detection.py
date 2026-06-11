"""
Diagnostic Script for PlantVillage Disease Detection
Tests if model is working and provides sample test images
"""

import os
import json
from pathlib import Path
import shutil

def check_model_status():
    """Check if the disease detection model exists and is properly configured."""
    print("\n" + "="*70)
    print("🔍 MODEL STATUS CHECK")
    print("="*70)
    
    model_path = Path("models/disease_detector_model.h5")
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"✅ Model found: {model_path} ({size_mb:.1f} MB)")
    else:
        print(f"❌ Model NOT found: {model_path}")
        print("   → Model needs to be trained first!")
        return False
    
    return True

def check_config():
    """Check if PlantVillage config is properly loaded."""
    print("\n" + "="*70)
    print("📋 CONFIGURATION CHECK")
    print("="*70)
    
    config_path = Path("data/disease_config_plantvillage.json")
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        crops = list(config.get("crops", {}).keys())
        total_diseases = config.get("total_diseases", 0)
        
        print(f"✅ Config found: {config_path}")
        print(f"   → Total crops: {len(crops)}")
        print(f"   → Total diseases: {total_diseases}")
        print(f"   → Crops: {', '.join(crops)}")
        return True
    else:
        print(f"❌ Config NOT found: {config_path}")
        return False

def get_sample_images():
    """Find and list sample images from PlantVillage dataset."""
    print("\n" + "="*70)
    print("📸 SAMPLE IMAGES FROM PLANTVILLAGE DATASET")
    print("="*70)
    
    data_dir = Path("data/plantvillage_processed")
    if not data_dir.exists():
        print(f"❌ PlantVillage data directory not found: {data_dir}")
        return []
    
    samples = []
    for crop_dir in sorted(data_dir.iterdir()):
        if not crop_dir.is_dir():
            continue
        
        # Skip plain crop folders, focus on disease folders
        if "___" not in crop_dir.name:
            continue
        
        # Find images in this disease folder
        images = list(crop_dir.glob("*.jpg")) + list(crop_dir.glob("*.JPG")) + list(crop_dir.glob("*.png"))
        
        if images and len(samples) < 10:  # Get first 10 samples
            sample_image = images[0]
            samples.append({
                'disease': crop_dir.name,
                'path': str(sample_image),
                'count': len(images)
            })
            print(f"✅ {crop_dir.name}")
            print(f"   → Sample: {sample_image.name}")
            print(f"   → Total images: {len(images)}")
    
    return samples

def copy_test_images():
    """Copy sample test images to a test folder for easy access."""
    print("\n" + "="*70)
    print("📁 CREATING TEST IMAGE FOLDER")
    print("="*70)
    
    test_folder = Path("test_images")
    test_folder.mkdir(exist_ok=True)
    
    data_dir = Path("data/plantvillage_processed")
    if not data_dir.exists():
        print("❌ PlantVillage data not found")
        return
    
    count = 0
    for crop_dir in sorted(data_dir.iterdir()):
        if not crop_dir.is_dir() or "___" not in crop_dir.name:
            continue
        
        images = list(crop_dir.glob("*.jpg")) + list(crop_dir.glob("*.JPG")) + list(crop_dir.glob("*.png"))
        
        if images:
            # Copy first image from each disease
            src = images[0]
            dst_name = f"{crop_dir.name}_sample.jpg"
            dst = test_folder / dst_name
            
            shutil.copy2(src, dst)
            print(f"✅ Copied: {dst_name}")
            count += 1
    
    print(f"\n✅ Created {count} test images in: {test_folder}/")
    print("   → Use these images to test the disease detection!")
    return test_folder

def provide_instructions():
    """Provide instructions for testing."""
    print("\n" + "="*70)
    print("📖 INSTRUCTIONS TO FIX 'UNKNOWN' CROP TYPE")
    print("="*70)
    
    print("""
1. ISSUE: Model is not trained with PlantVillage data
   → The model needs to be trained first to recognize diseases
   
2. SOLUTION OPTIONS:
   
   Option A: Train the model (RECOMMENDED)
   ─────────────────────────────────────────
   Run: python training/train_disease_detector_plantvillage.py
   
   This will:
   • Load PlantVillage dataset from data/plantvillage_train/
   • Train MobileNetV2 with transfer learning
   • Save the trained model to models/disease_detector_model.h5
   • Enable proper disease and crop detection
   
   Option B: Use a pre-trained model
   ─────────────────────────────────
   If you have a pre-trained PlantVillage model:
   • Place it in: models/disease_detector_model.h5
   • The app will automatically use it
   
3. AFTER TRAINING:
   • Restart the Streamlit app
   • Upload test images from test_images/ folder
   • Crop type will now show correctly!

4. TEST WITH SAMPLE IMAGES:
   • Check the test_images/ folder
   • Try uploading any of these images
   • The crop type and disease will be detected
    """)

# Main execution
if __name__ == "__main__":
    print("\n🌾 SMART AGROAI - DIAGNOSTIC REPORT")
    print("="*70)
    
    # Run checks
    model_ok = check_model_status()
    config_ok = check_config()
    samples = get_sample_images()
    
    # Copy test images
    test_folder = copy_test_images()
    
    # Provide instructions
    provide_instructions()
    
    # Summary
    print("\n" + "="*70)
    print("📊 SUMMARY")
    print("="*70)
    
    if not model_ok:
        print("⚠️  Model is missing - Need to train or provide pre-trained model")
        print("\nTo train the model, run:")
        print("   python training/train_disease_detector_plantvillage.py")
    else:
        print("✅ Model exists")
    
    if config_ok:
        print("✅ Configuration is proper")
    else:
        print("❌ Configuration missing")
    
    if test_folder:
        print(f"✅ Test images ready in {test_folder}/")
    
    print("\n" + "="*70)
