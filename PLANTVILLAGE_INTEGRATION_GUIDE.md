# PlantVillage Dataset Integration Guide

## Overview
This guide explains how to integrate the PlantVillage dataset (54,306 images across 14 crops) into your Smart AgroAI system for production-grade disease detection predictions.

## Dataset Information

### PlantVillage Dataset Facts
- **Total Images**: 54,306 high-quality leaf images
- **Crops Covered**: 14 species
- **Disease Classes**: 38 unique diseases
- **License**: CC0 (Public Domain)
- **Source**: https://github.com/spMohanty/PlantVillage-Dataset

### Crops Included
1. **Apple** - 4 classes (Healthy, Scab, Black Rot, Cedar Apple Rust)
2. **Blueberry** - 2 classes (Healthy, Blueberry Scorch Virus)
3. **Cherry** - 2 classes (Healthy, Powdery Mildew)
4. **Corn** - 4 classes (Healthy, Cercospora Leaf Spot, Common Rust, Northern Leaf Blight)
5. **Grape** - 4 classes (Healthy, Black Rot, Esca, Leaf Blight)
6. **Peach** - 2 classes (Healthy, Bacterial Spot)
7. **Pepper** - 2 classes (Healthy, Bacterial Spot)
8. **Potato** - 3 classes (Healthy, Early Blight, Late Blight)
9. **Raspberry** - 1 class (Healthy)
10. **Soybean** - 2 classes (Healthy, Frogeye Leaf Spot)
11. **Squash** - 2 classes (Healthy, Powdery Mildew)
12. **Strawberry** - 2 classes (Healthy, Leaf Scorch)
13. **Tomato** - 10 classes (Healthy, Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Tomato Yellow Leaf Curl Virus, Tomato Mosaic Virus)
14. **Wheat** - 3 classes (Healthy, Septoria, Stripe Rust)

## Setup Steps

### Step 1: Start Download
```bash
cd "c:\minor project"
python download_plantvillage.py
```

**Expected Duration**: 10-30 minutes (depends on internet speed)
**Download Size**: ~3-4GB
**Extracted Size**: ~7-8GB

**What This Does:**
- Downloads PlantVillage dataset from GitHub (~3-4GB)
- Extracts and organizes images by crop and disease
- Creates disease configuration JSON file
- Generates class mapping for model training
- Creates 80:20 train/test split

**Output Directories:**
```
data/
├── plantvillage_processed/           # Raw extracted images
│   ├── Apple/
│   │   ├── Apple_scab/
│   │   ├── Black_rot/
│   │   └── ...
│   ├── Tomato/
│   │   ├── Early_blight/
│   │   ├── Late_blight/
│   │   └── ...
│   └── [12 other crops]
├── plantvillage_train/               # 80% training split
│   ├── Apple/
│   ├── Tomato/
│   └── ...
├── plantvillage_test/                # 20% test split
│   ├── Apple/
│   ├── Tomato/
│   └── ...
├── disease_config_plantvillage.json  # Full disease mapping
├── class_mapping_plantvillage.json   # Index to disease name mapping
└── dataset_manifest.json             # Dataset information
```

### Step 2: Setup Integration
```bash
python setup_plantvillage_integration.py
```

**What This Does:**
- Updates `config.py` with PlantVillage settings
- Creates dataset manifest file
- Configures model parameters for PlantVillage (25 epochs, batch size 32, etc.)

### Step 3: Train Disease Detection Model
```bash
python training/train_disease_detector_plantvillage.py
```

**Training Details:**
- **Architecture**: MobileNetV2 (transfer learning)
- **Input Size**: 224×224 pixels
- **Batch Size**: 32
- **Epochs**: 25
- **Learning Rate**: 0.001
- **Dropout**: 0.5
- **Expected Duration**: 2-6 hours (depending on GPU)
- **Data Augmentation**: Yes (rotation, zoom, shift, etc.)

**Output:**
- Model saved to: `models/disease_detector_plantvillage.h5`
- Class labels saved to: `data/class_labels_plantvillage.json`

### Step 4: Test Predictions
```bash
python -c "
from inference.disease_detection_plantvillage import PlantDiseaseDetector
detector = PlantDiseaseDetector(use_plantvillage=True)
print('Classes loaded:', len(detector.class_labels))
print('Sample classes:', list(detector.class_labels.values())[:5])
"
```

**Expected Output:**
```
Classes loaded: 38
Sample classes: ['Apple_Apple_scab', 'Apple_Black_rot', 'Corn_Common_rust', ...]
```

## File Structure

### Key Configuration Files

#### 1. `disease_config_plantvillage.json`
Contains complete PlantVillage disease mapping:
```json
{
  "dataset": "PlantVillage",
  "crops": {
    "Tomato": {
      "diseases": {
        "Early_blight": {
          "id": 12,
          "name": "Early_blight",
          "severity": "Variable",
          "image_count": 1000
        }
      }
    }
  },
  "all_diseases": [...]
}
```

#### 2. `class_labels_plantvillage.json`
Index to disease name mapping for model predictions:
```json
{
  "class_labels": [
    "Apple_Apple_scab",
    "Apple_Black_rot",
    "Corn_Cercospora_leaf_spot_Gray_leaf_spot",
    ...
  ],
  "num_classes": 38
}
```

#### 3. `dataset_manifest.json`
Metadata about the dataset:
```json
{
  "dataset": "PlantVillage",
  "total_images": 54306,
  "disease_classes": 38,
  "crops": ["Apple", "Blueberry", ..., "Wheat"],
  "data_structure": {
    "train": "data/plantvillage_train/",
    "test": "data/plantvillage_test/"
  }
}
```

## Using PlantVillage in Your Application

### Option 1: Updated Disease Detection Module
Use the new PlantVillage-integrated module:

```python
from inference.disease_detection_plantvillage import PlantDiseaseDetector

# Initialize with PlantVillage dataset
detector = PlantDiseaseDetector(use_plantvillage=True)
detector.load_model('models/disease_detector_plantvillage.h5')

# Make prediction
result = detector.predict('path/to/leaf/image.jpg')
print(f"Disease: {result['disease']}")
print(f"Crop: {result['crop']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Option 2: Direct Dataset Access
Access raw PlantVillage images for custom analysis:

```python
import os
from pathlib import Path

plantvillage_path = Path('data/plantvillage_processed')

# List all tomato disease images
tomato_path = plantvillage_path / 'Tomato'
for disease_dir in tomato_path.iterdir():
    disease_name = disease_dir.name
    image_count = len(list(disease_dir.glob('*.jpg')))
    print(f"{disease_name}: {image_count} images")
```

### Option 3: Streamlit Web App Integration
The web app automatically uses PlantVillage if available:

```bash
streamlit run app/streamlit_app.py
```

Navigate to:
- **Disease Detection** tab
- Upload a leaf image
- Get predictions with PlantVillage disease names

## Performance Metrics

### Expected Model Performance

With MobileNetV2 transfer learning on PlantVillage dataset:

```
Training Accuracy:     ~92-95%
Validation Accuracy:   ~88-91%
Test Accuracy:         ~85-89%
Training Time:         2-6 hours (GPU)
Inference Time:        ~50-100ms per image
```

### Sample Predictions
```
Input: Tomato leaf image
├── Disease: Early_blight
├── Crop: Tomato
├── Confidence: 0.94 (94%)
├── Image Count in Training: 1000
└── Recommendations:
    ├── Remove infected leaves
    ├── Improve air circulation
    └── Apply fungicide spray
```

## Troubleshooting

### Download Issues

**Problem**: Download times out
**Solution**: 
- Try again (network may be temporarily slow)
- Or manually download from https://github.com/spMohanty/PlantVillage-Dataset
- Extract to `data/plantvillage/` and run the script again

**Problem**: Insufficient disk space
**Solution**:
- Required: ~10GB free space (for raw + processed)
- Delete unnecessary files: `rm -r data/plantvillage/` keeps only organized data
- Or process in smaller batches

### Training Issues

**Problem**: Out of memory errors
**Solution**:
- Reduce batch size: Change `batch_size = 16` in config
- Reduce image resolution: Change `img_height = 192` in config
- Use CPU if GPU memory is limited (slower)

**Problem**: Training too slow
**Solution**:
- Enable GPU: Ensure TensorFlow GPU is installed
- Use Google Colab: Free GPU for training
- Use smaller model: EfficientNetB0 instead of ResNet50

## Switching Between Datasets

### Use Original Synthetic Dataset
```python
detector = PlantDiseaseDetector(use_plantvillage=False)
detector.load_model('models/disease_detector_model.h5')
```

### Use PlantVillage Dataset
```python
detector = PlantDiseaseDetector(use_plantvillage=True)
detector.load_model('models/disease_detector_plantvillage.h5')
```

## Advanced: Custom Fine-tuning

To further improve accuracy for specific crops:

```python
from training.train_disease_detector_plantvillage import PlantVillageModelTrainer

trainer = PlantVillageModelTrainer(dataset_path='data/plantvillage_train')
trainer.load_class_labels()
trainer.build_model()
trainer.compile_model(learning_rate=0.0001)  # Lower LR for fine-tuning

# Load pre-trained weights
trainer.model.load_weights('models/disease_detector_plantvillage.h5')

# Train on specific subset
train_generator = trainer.prepare_data()
trainer.train(train_generator)
trainer.save_model('models/disease_detector_finetuned.h5')
```

## Dataset Citations

If using PlantVillage in publications, cite:

```
Hughes, D., & Salathé, M. (2015). An open access repository of images on 
plant health to enable the development of mobile disease diagnostics. 
arXiv preprint arXiv:1511.08060.
```

## Next Steps

1. ✅ Run `python download_plantvillage.py`
2. ✅ Run `python setup_plantvillage_integration.py`
3. ✅ Run `python training/train_disease_detector_plantvillage.py`
4. ✅ Test: `streamlit run app/streamlit_app.py`
5. ✅ Upload leaf images and get predictions with PlantVillage disease names

---

**Status**: All PlantVillage integration files created and ready to use!
