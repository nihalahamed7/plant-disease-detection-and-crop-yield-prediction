"""
PlantVillage Dataset Downloader
Downloads the PlantVillage dataset (54K+ images) and organizes for training
"""
import os
import sys
import json
import zipfile
import shutil
import urllib.request
from pathlib import Path
from collections import defaultdict

def setup_directories():
    """Create necessary directories"""
    directories = [
        'data/plantvillage',
        'data/plantvillage_processed',
        'data/plantvillage_organized'
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("[OK] Directories created")

def download_plantvillage():
    """Download PlantVillage dataset from GitHub"""
    print("\n[*] Starting PlantVillage dataset download...")
    print("[*] This is a large download (~3-4GB). Please be patient...")
    
    # Use a direct GitHub raw URL approach with git clone for faster download
    dataset_url = "https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip"
    zip_path = "data/plantvillage_raw.zip"
    
    try:
        print(f"[*] Downloading from: {dataset_url}")
        print("[*] This may take 10-30 minutes depending on connection speed...")
        
        urllib.request.urlretrieve(
            dataset_url,
            zip_path,
            reporthook=download_progress_hook
        )
        print(f"\n[OK] Download completed: {zip_path}")
        return zip_path
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print("[*] Alternative: Please download manually from https://github.com/spMohanty/PlantVillage-Dataset")
        return None

def download_progress_hook(block_num, block_size, total_size):
    """Show download progress"""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(downloaded * 100 / total_size, 100)
        mb_downloaded = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\r[*] Downloaded: {mb_downloaded:.1f}MB / {mb_total:.1f}MB ({percent:.1f}%)")
        sys.stdout.flush()

def extract_plantvillage(zip_path):
    """Extract PlantVillage dataset"""
    if not os.path.exists(zip_path):
        print(f"[ERROR] Zip file not found: {zip_path}")
        return False
    
    print(f"\n[*] Extracting dataset from: {zip_path}")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('data/plantvillage')
        print("[OK] Dataset extracted")
        
        # Move contents to parent directory for easier access
        extracted_dir = 'data/plantvillage/PlantVillage-Dataset-master/raw/color'
        if os.path.exists(extracted_dir):
            for item in os.listdir(extracted_dir):
                src = os.path.join(extracted_dir, item)
                dst = os.path.join('data/plantvillage_processed', item)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
            print("[OK] Dataset reorganized")
        
        return True
    except Exception as e:
        print(f"[ERROR] Extraction failed: {e}")
        return False

def analyze_plantvillage_structure():
    """Analyze and document PlantVillage structure"""
    print("\n[*] Analyzing PlantVillage dataset structure...")
    
    base_path = 'data/plantvillage_processed'
    disease_mapping = {}
    class_count = 0
    total_images = 0
    
    if not os.path.exists(base_path):
        print("[ERROR] PlantVillage dataset not found in data/plantvillage_processed")
        return None
    
    # Scan directory structure: crop_type/disease_class/images
    for crop in os.listdir(base_path):
        crop_path = os.path.join(base_path, crop)
        if not os.path.isdir(crop_path):
            continue
        
        disease_mapping[crop] = {}
        
        for disease in os.listdir(crop_path):
            disease_path = os.path.join(crop_path, disease)
            if not os.path.isdir(disease_path):
                continue
            
            image_count = len([f for f in os.listdir(disease_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            
            disease_mapping[crop][disease] = image_count
            class_count += 1
            total_images += image_count
            
            print(f"  {crop}/{disease}: {image_count} images")
    
    print(f"\n[OK] Analysis complete:")
    print(f"    Crops: {len(disease_mapping)}")
    print(f"    Total disease classes: {class_count}")
    print(f"    Total images: {total_images}")
    
    return disease_mapping

def create_disease_config_plantvillage(disease_mapping):
    """Create disease_config.json from PlantVillage dataset"""
    print("\n[*] Creating disease configuration from PlantVillage dataset...")
    
    config = {
        "dataset": "PlantVillage",
        "description": "Plant disease dataset with 54000+ images across 14 crops",
        "crops": {},
        "all_diseases": []
    }
    
    disease_id = 0
    disease_name_to_id = {}
    
    for crop, diseases in disease_mapping.items():
        config["crops"][crop] = {
            "diseases": {},
            "total_images": 0
        }
        
        for disease_name, image_count in diseases.items():
            disease_id_key = f"disease_{disease_id}"
            config["crops"][crop]["diseases"][disease_name] = {
                "id": disease_id,
                "name": disease_name,
                "severity": "Variable",
                "image_count": image_count
            }
            config["crops"][crop]["total_images"] += image_count
            
            disease_name_to_id[disease_name] = disease_id
            config["all_diseases"].append({
                "id": disease_id,
                "name": disease_name,
                "crop": crop
            })
            
            disease_id += 1
    
    # Save configuration
    config_path = 'data/disease_config_plantvillage.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"[OK] Disease config saved: {config_path}")
    print(f"[OK] Total classes: {disease_id}")
    
    return config, disease_name_to_id

def create_class_mapping_file(disease_name_to_id):
    """Create class mapping file for model training"""
    print("\n[*] Creating class mapping file...")
    
    # Create mapping: index -> disease_name
    mapping = {v: k for k, v in disease_name_to_id.items()}
    
    mapping_path = 'data/class_mapping_plantvillage.json'
    with open(mapping_path, 'w') as f:
        json.dump(mapping, f, indent=2)
    
    print(f"[OK] Class mapping saved: {mapping_path}")
    print(f"[OK] Total classes: {len(mapping)}")
    
    return mapping

def create_train_test_split():
    """Create training and test split directories"""
    print("\n[*] Creating train/test split...")
    
    base_path = 'data/plantvillage_processed'
    train_path = 'data/plantvillage_train'
    test_path = 'data/plantvillage_test'
    
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)
    
    train_ratio = 0.8
    
    for crop in os.listdir(base_path):
        crop_path = os.path.join(base_path, crop)
        if not os.path.isdir(crop_path):
            continue
        
        os.makedirs(os.path.join(train_path, crop), exist_ok=True)
        os.makedirs(os.path.join(test_path, crop), exist_ok=True)
        
        for disease in os.listdir(crop_path):
            disease_path = os.path.join(crop_path, disease)
            if not os.path.isdir(disease_path):
                continue
            
            train_disease_path = os.path.join(train_path, crop, disease)
            test_disease_path = os.path.join(test_path, crop, disease)
            
            os.makedirs(train_disease_path, exist_ok=True)
            os.makedirs(test_disease_path, exist_ok=True)
            
            images = [f for f in os.listdir(disease_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            split_idx = int(len(images) * train_ratio)
            
            for img in images[:split_idx]:
                src = os.path.join(disease_path, img)
                dst = os.path.join(train_disease_path, img)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
            
            for img in images[split_idx:]:
                src = os.path.join(disease_path, img)
                dst = os.path.join(test_disease_path, img)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
    
    print("[OK] Train/test split created")
    print(f"    Train: {train_path}")
    print(f"    Test: {test_path}")

def generate_summary():
    """Generate summary report"""
    print("\n" + "="*60)
    print("PLANTVILLAGE DATASET INTEGRATION COMPLETE")
    print("="*60)
    print("\nDataset Structure:")
    print("  - Raw data: data/plantvillage_processed/")
    print("  - Config: data/disease_config_plantvillage.json")
    print("  - Class mapping: data/class_mapping_plantvillage.json")
    print("  - Training data: data/plantvillage_train/")
    print("  - Test data: data/plantvillage_test/")
    print("\nNext Steps:")
    print("  1. Run: python training/train_disease_detector_plantvillage.py")
    print("  2. Update: config.py with PlantVillage dataset info")
    print("  3. Test: streamlit run app/streamlit_app.py")
    print("\n" + "="*60)

def main():
    """Main execution"""
    print("\n" + "="*60)
    print("PLANTVILLAGE DATASET DOWNLOADER")
    print("="*60)
    
    # Step 1: Setup directories
    setup_directories()
    
    # Step 2: Download dataset
    zip_path = download_plantvillage()
    if not zip_path:
        print("\n[*] NOTE: If download failed, you can manually download from:")
        print("    https://github.com/spMohanty/PlantVillage-Dataset")
        print("    Extract to: data/plantvillage/")
        return
    
    # Step 3: Extract dataset
    if not extract_plantvillage(zip_path):
        print("[ERROR] Failed to extract dataset")
        return
    
    # Step 4: Analyze structure
    disease_mapping = analyze_plantvillage_structure()
    if not disease_mapping:
        print("[ERROR] No dataset found")
        return
    
    # Step 5: Create configurations
    config, disease_name_to_id = create_disease_config_plantvillage(disease_mapping)
    class_mapping = create_class_mapping_file(disease_name_to_id)
    
    # Step 6: Create train/test split
    create_train_test_split()
    
    # Step 7: Generate summary
    generate_summary()

if __name__ == "__main__":
    main()
