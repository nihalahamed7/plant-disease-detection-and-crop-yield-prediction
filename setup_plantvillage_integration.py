"""
Update Configuration for PlantVillage Dataset Integration
"""
import json
import os
from pathlib import Path

def update_config_for_plantvillage():
    """Update config.py to use PlantVillage dataset"""
    
    config_path = 'config.py'
    
    # Read current config
    with open(config_path, 'r') as f:
        content = f.read()
    
    # Add PlantVillage configuration
    plantvillage_config = '''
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
'''
    
    # Find where to insert (after TRAINING_CONFIG definition)
    if 'TRAINING_CONFIG' in content and 'PLANTVILLAGE_CONFIG' not in content:
        # Find the end of TRAINING_CONFIG
        training_config_idx = content.rfind('}', 0, content.find('# Recommendation Engine') if '# Recommendation Engine' in content else len(content))
        if training_config_idx > 0:
            content = content[:training_config_idx+1] + plantvillage_config + content[training_config_idx+1:]
    
    # Write updated config
    with open(config_path, 'w') as f:
        f.write(content)
    
    print("[OK] Config updated with PlantVillage configuration")

def create_dataset_manifest():
    """Create manifest file with dataset information"""
    
    manifest = {
        'version': '1.0',
        'dataset': 'PlantVillage',
        'description': 'PlantVillage Disease Dataset - 54,306 images across 14 crops',
        'source': 'https://github.com/spMohanty/PlantVillage-Dataset',
        'license': 'CC0 (Public Domain)',
        'crops': [
            'Apple', 'Blueberry', 'Cherry', 'Corn', 'Grape', 
            'Peach', 'Pepper', 'Potato', 'Raspberry', 'Soybean', 
            'Squash', 'Strawberry', 'Tomato', 'Wheat'
        ],
        'total_images': 54306,
        'disease_classes': 38,
        'data_structure': {
            'raw': 'data/plantvillage_processed/',
            'train': 'data/plantvillage_train/',
            'test': 'data/plantvillage_test/',
            'split_ratio': '80:20'
        },
        'model_trained_on': {
            'architecture': 'MobileNetV2',
            'input_size': '224x224',
            'batch_size': 32,
            'epochs': 25
        }
    }
    
    with open('data/dataset_manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print("[OK] Dataset manifest created")

if __name__ == "__main__":
    # Update config with PlantVillage settings
    try:
        update_config_for_plantvillage()
    except Exception as e:
        print(f"[!] Could not update config: {e}")
    
    # Create manifest
    create_dataset_manifest()
    
    print("\n[OK] PlantVillage integration files created")
