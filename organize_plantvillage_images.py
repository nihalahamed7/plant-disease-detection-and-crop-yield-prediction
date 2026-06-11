"""
Organize PlantVillage Images After Download
Moves images from raw download to organized training structure
"""

import os
import shutil
from pathlib import Path
import json

def organize_plantvillage_images():
    """Organize downloaded PlantVillage images into standard structure"""
    
    print("=" * 70)
    print("PLANTVILLAGE IMAGE ORGANIZER")
    print("=" * 70)
    
    # Define source and target paths
    source_base = Path('data/plantvillage_raw')
    target_base = Path('data/plantvillage_processed')
    
    # Common possible locations of extracted images
    possible_paths = [
        source_base / 'PlantVillage-Dataset-master' / 'raw' / 'color',
        source_base / 'PlantVillage-Dataset' / 'raw' / 'color',
        source_base / 'raw' / 'color',
        source_base,
    ]
    
    # Find actual source path
    source_path = None
    for path in possible_paths:
        if path.exists():
            # Check if it contains crop directories
            subdirs = list(path.iterdir())
            if any(d.is_dir() for d in subdirs):
                source_path = path
                print(f"\n[OK] Found images at: {source_path}")
                break
    
    if not source_path:
        print("\n[ERROR] Could not find PlantVillage images!")
        print("Expected structure:")
        print("  data/plantvillage_raw/PlantVillage-Dataset-master/raw/color/")
        print("\nPlease:")
        print("  1. Download PlantVillage from GitHub")
        print("  2. Extract to: data/plantvillage_raw/")
        print("  3. Run this script again")
        return False
    
    # Create target directory
    target_base.mkdir(parents=True, exist_ok=True)
    
    # Copy images
    print("\n[*] Organizing images...")
    total_images = 0
    crops_found = {}
    
    for crop_dir in source_path.iterdir():
        if not crop_dir.is_dir():
            continue
        
        crop_name = crop_dir.name
        target_crop = target_base / crop_name
        
        print(f"\n  Processing crop: {crop_name}")
        crops_found[crop_name] = {}
        
        # Copy disease subdirectories
        for disease_dir in crop_dir.iterdir():
            if not disease_dir.is_dir():
                continue
            
            disease_name = disease_dir.name
            target_disease = target_crop / disease_name
            
            # Count images
            images = list(disease_dir.glob('*.jpg')) + list(disease_dir.glob('*.jpeg')) + list(disease_dir.glob('*.png'))
            image_count = len(images)
            
            if image_count > 0:
                # Create target directory
                target_disease.mkdir(parents=True, exist_ok=True)
                
                # Copy images
                for img in images:
                    shutil.copy2(img, target_disease / img.name)
                
                crops_found[crop_name][disease_name] = image_count
                total_images += image_count
                
                print(f"    {disease_name}: {image_count} images")
    
    print(f"\n[OK] Organization complete!")
    print(f"    Total images: {total_images}")
    print(f"    Crops: {len(crops_found)}")
    
    # Create train/test split
    print("\n[*] Creating train/test split (80:20)...")
    create_train_test_split(target_base, crops_found)
    
    # Save crop information
    info_file = Path('data/plantvillage_crops.json')
    with open(info_file, 'w') as f:
        json.dump(crops_found, f, indent=2)
    print(f"[OK] Crop information saved: {info_file}")
    
    return True

def create_train_test_split(base_path, crops_info):
    """Create 80:20 train/test split"""
    
    train_path = Path('data/plantvillage_train')
    test_path = Path('data/plantvillage_test')
    
    train_path.mkdir(parents=True, exist_ok=True)
    test_path.mkdir(parents=True, exist_ok=True)
    
    train_count = 0
    test_count = 0
    
    for crop_name, diseases in crops_info.items():
        crop_base = base_path / crop_name
        
        train_crop = train_path / crop_name
        test_crop = test_path / crop_name
        
        train_crop.mkdir(parents=True, exist_ok=True)
        test_crop.mkdir(parents=True, exist_ok=True)
        
        for disease_name, image_count in diseases.items():
            disease_base = crop_base / disease_name
            
            train_disease = train_crop / disease_name
            test_disease = test_crop / disease_name
            
            train_disease.mkdir(parents=True, exist_ok=True)
            test_disease.mkdir(parents=True, exist_ok=True)
            
            # Get all images
            images = list(disease_base.glob('*.jpg')) + list(disease_base.glob('*.jpeg')) + list(disease_base.glob('*.png'))
            
            # Split at 80%
            split_idx = int(len(images) * 0.8)
            
            # Copy to training
            for img in images[:split_idx]:
                shutil.copy2(img, train_disease / img.name)
                train_count += 1
            
            # Copy to test
            for img in images[split_idx:]:
                shutil.copy2(img, test_disease / img.name)
                test_count += 1
    
    print(f"    Train: {train_count} images")
    print(f"    Test: {test_count} images")

def main():
    print("\n[*] This script will organize downloaded PlantVillage images")
    print("[*] Make sure you have downloaded and extracted the dataset first\n")
    
    response = input("Continue? (yes/no): ").strip().lower()
    if response != 'yes':
        print("Aborted.")
        return
    
    success = organize_plantvillage_images()
    
    if success:
        print("\n" + "=" * 70)
        print("[OK] Next steps:")
        print("=" * 70)
        print("\n1. Run setup integration:")
        print("   python setup_plantvillage_integration.py")
        print("\n2. Train the model (optional, for better accuracy):")
        print("   python training/train_disease_detector_plantvillage.py")
        print("\n3. Test in web app:")
        print("   streamlit run app/streamlit_app.py")
    else:
        print("\n[ERROR] Failed to organize images. Please check paths and try again.")

if __name__ == "__main__":
    main()
