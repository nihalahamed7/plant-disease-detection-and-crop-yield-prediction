# 🌾 Smart AgroAI: Integrated Plant Disease Detection & Crop Yield Prediction System

## 📋 Project Overview

**Smart AgroAI** is a comprehensive final-year engineering project that integrates **Deep Learning**, **Machine Learning**, and **Intelligent Recommendations** to create a practical, scalable agricultural intelligence system.

### 🎯 Project Goal

Build an end-to-end system that:
1. **Detects plant diseases** from leaf images using CNN/Transfer Learning
2. **Predicts crop yield** using ML models with climate and soil data
3. **Provides intelligent recommendations** for optimal crop management
4. Is **practical, scalable, and suitable for academic evaluation and research publication**

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│           SMART AGROAI - THREE-MODULE SYSTEM               │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  MODULE 1: DISEASE DETECTION    MODULE 2: YIELD PREDICTION │
│  ├─ CNN/Transfer Learning        ├─ XGBoost               │
│  ├─ MobileNetV2/ResNet50         ├─ Random Forest         │
│  ├─ Input: Leaf Images           ├─ Input: Soil/Climate  │
│  └─ Output: Disease + Severity   └─ Output: Yield Risk    │
│                                                               │
│         MODULE 3: RECOMMENDATION ENGINE                      │
│         ├─ Fertilizer Suggestions                           │
│         ├─ Disease Control Measures                         │
│         └─ Irrigation Scheduling                            │
│                                                               │
│         STREAMLIT WEB INTERFACE                             │
│         ├─ Image Upload & Analysis                          │
│         ├─ Data Input & Visualization                       │
│         └─ Recommendation Reports                           │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
minor project/
├── config.py                          # Centralized configuration
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
│
├── data/                             # Data directory
│   ├── raw_images/                   # Raw leaf images
│   ├── processed_images/             # Preprocessed images
│   ├── datasets/                     # Dataset files
│   ├── splits/                       # Train/test splits
│   └── yield_data.csv               # Historical yield data
│
├── models/                           # Trained models
│   ├── disease_detection_model.h5   # CNN model
│   ├── yield_prediction_model.pkl   # ML model
│   └── weights/                      # Model weights
│
├── training/                         # Training scripts
│   ├── train_disease_detector.py    # Train disease model
│   ├── train_yield_predictor.py     # Train yield model
│   ├── checkpoints/                  # Training checkpoints
│   └── logs/                         # Training logs
│
├── inference/                        # Inference modules (Core Logic)
│   ├── disease_detection.py         # MODULE 1
│   ├── yield_prediction.py          # MODULE 2
│   └── recommendation_engine.py     # MODULE 3
│
├── app/                             # Web interface
│   └── streamlit_app.py             # Streamlit UI
│
└── utils/                           # Utility functions
    ├── utilities.py                 # Helpers & functions
    └── preprocessing.py             # Data preprocessing
```

---

## 🚀 Quick Start

### 1. **Installation**

```bash
# Clone/navigate to project
cd "c:\minor project"

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. **Run the Streamlit App**

```bash
streamlit run app/streamlit_app.py
```

The app will open at `http://localhost:8501`

### 3. **Run Examples**

```bash
# Test Disease Detection
python -m inference.disease_detection

# Test Yield Prediction
python -m inference.yield_prediction

# Test Recommendations
python -m inference.recommendation_engine
```

---

## 📚 Module Documentation

### **MODULE 1: Plant Disease Detection**

#### 🔍 Features
- Pre-trained transfer learning models (MobileNetV2, ResNet50, EfficientNetB0)
- 38+ disease categories from PlantVillage dataset
- Real-time image analysis with confidence scores
- Severity assessment (Low/Medium/High)

#### 📊 Supported Diseases
- **Fungal**: Early Blight, Late Blight, Powdery Mildew, Rust
- **Bacterial**: Leaf Spot, Blight, Wilt
- **Viral**: Leaf Curl, Mosaic, Ring Spot
- And 30+ more categories

#### 💻 Usage Example

```python
from inference.disease_detection import PlantDiseaseDetector

# Initialize
detector = PlantDiseaseDetector(
    model_name="MobileNetV2",
    num_classes=38,
    input_size=(224, 224)
)

# Build and compile
detector.build_model()
detector.compile_model(learning_rate=0.001)

# Train
train_gen, val_gen = detector.prepare_data("path/to/train", "path/to/val")
history = detector.train(train_gen, val_gen, epochs=50)

# Predict
result = detector.predict("leaf_image.jpg")
# Returns: {
#     'disease': 'Early Blight',
#     'confidence': 0.92,
#     'severity': 'Medium',
#     'top_predictions': [...]
# }
```

#### 📈 Evaluation Metrics
- **Accuracy**: Target ≥ 85%
- **Precision**: Target ≥ 80%
- **Recall**: Target ≥ 80%
- **F1-Score**: Target ≥ 80%

---

### **MODULE 2: Crop Yield Prediction**

#### 📊 Features
- Multiple ML models: Linear Regression, Random Forest, XGBoost
- Automatic feature scaling and normalization
- Risk level assessment (Low/Medium/High)
- Cross-validation and evaluation

#### 📥 Input Features
- **Crop Type**: Rice, Wheat, Corn, Sugarcane, Cotton, Potato
- **Soil Properties**: Nitrogen, Phosphorus, Potassium, pH
- **Climate Factors**: Rainfall, Temperature, Humidity
- **Historical Data**: Previous yield records

#### 💻 Usage Example

```python
from inference.yield_prediction import CropYieldPredictor

# Initialize
predictor = CropYieldPredictor(model_type="xgboost", random_state=42)

# Prepare data
X_train, X_test, y_train, y_test = predictor.prepare_data(
    "data/yield_data.csv",
    test_size=0.2,
    scaler_type="standardscaler"
)

# Train
predictor.train(X_train, y_train, cv=5)

# Evaluate
metrics = predictor.evaluate(X_test, y_test)
# Returns RMSE, MAE, R², predictions

# Predict for new data
prediction = predictor.predict({
    'crop_type': 'rice',
    'soil_nitrogen': 50,
    'soil_phosphorus': 30,
    'soil_potassium': 150,
    'soil_ph': 6.8,
    'rainfall': 1200,
    'temperature': 28,
    'humidity': 70,
    'historical_yield': 5000
})
# Returns: {
#     'predicted_yield': 5200.5,
#     'risk_level': 'low',
#     'confidence': 0.95
# }
```

#### 📈 Evaluation Metrics
- **RMSE**: Target ≤ 500 kg/hectare
- **MAE**: Target ≤ 400 kg/hectare
- **R²**: Target ≥ 0.75

---

### **MODULE 3: Recommendation Engine**

#### 💡 Features
- Fertilizer recommendations based on soil analysis
- Disease control strategies (cultural, chemical, organic)
- Irrigation scheduling based on climate
- Comprehensive action plans with prioritization

#### 🧪 Fertilizer Recommendations
- Nitrogen/Phosphorus/Potassium deficiency treatment
- pH correction suggestions
- Cost and timeline information

#### 🦠 Disease Control
- Cultural measures (crop rotation, spacing, etc.)
- Chemical options (fungicides, bactericides)
- Organic alternatives (neem oil, bio-agents)

#### 💧 Irrigation Management
- Low/moderate/high rainfall adaptation
- Water requirement estimation
- Scheduling recommendations

#### 💻 Usage Example

```python
from inference.recommendation_engine import RecommendationEngine

engine = RecommendationEngine()

# Generate comprehensive recommendation
recommendations = engine.generate_comprehensive_recommendation(
    disease_result={
        'disease': 'Early Blight',
        'confidence': 0.92,
        'severity': 'Medium'
    },
    yield_prediction={
        'predicted_yield': 4800,
        'risk_level': 'medium'
    },
    soil_analysis={
        'nitrogen': 35,
        'phosphorus': 18,
        'potassium': 180,
        'pH': 6.5
    },
    climate_data={
        'rainfall': 350,
        'temperature': 28,
        'humidity': 65,
        'crop_type': 'potato'
    }
)

# Access recommendations
print(recommendations['disease_management'])
print(recommendations['fertilizer_management'])
print(recommendations['irrigation_management'])
print(recommendations['action_priority'])
```

#### 📋 Output
- Summary with key metrics
- Disease management plan
- Fertilizer recommendations
- Irrigation schedule
- Action priorities
- Risk factor identification

---

## 🎨 Web Interface (Streamlit)

### Pages

1. **Home**: Project overview and metrics
2. **Disease Detection**: Upload images and get disease predictions
3. **Yield Prediction**: Input crop data and get yield forecasts
4. **Recommendations**: View comprehensive action plans
5. **About**: Project information and technical details

### Running the App

```bash
streamlit run app/streamlit_app.py
```

Features:
- 📸 Image upload and preview
- 📊 Real-time predictions
- 📥 Download recommendations as JSON
- 📱 Responsive design

---

## 🔬 Training Scripts

### Train Disease Detection Model

```bash
python training/train_disease_detector.py
```

### Train Yield Prediction Model

```bash
python training/train_yield_predictor.py
```

---

## 📊 Data Preparation

### For Disease Detection

1. Organize images in directory structure:
```
data/processed_images/
├── disease_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── disease_2/
│   └── ...
└── ...
```

2. Recommended datasets:
   - PlantVillage (38 categories, 54,305 images)
   - Custom local dataset

### For Yield Prediction

1. Create CSV file with columns:
```
crop_type,soil_nitrogen,soil_phosphorus,soil_potassium,soil_ph,
rainfall,temperature,humidity,historical_yield,yield_kg_per_hectare
```

2. Example data format:
```csv
rice,50,30,150,6.8,1200,28,70,5000,5200
wheat,60,25,140,7.0,600,22,65,4000,4100
corn,70,35,160,6.5,800,25,60,3500,3800
```

---

## 🛠️ Configuration

Edit `config.py` to customize:

```python
# Disease Detection Settings
DISEASE_DETECTION_CONFIG = {
    "pretrained_model": "MobileNetV2",  # or ResNet50, EfficientNetB0
    "image_size": (224, 224),
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 0.001,
    # ... more settings
}

# Yield Prediction Settings
YIELD_PREDICTION_CONFIG = {
    "model_type": "xgboost",  # or 'linear', 'random_forest'
    "test_split": 0.2,
    "learning_rate": 0.1,
    # ... more settings
}
```

---

## 📈 Evaluation & Metrics

### Disease Detection
```
Accuracy:  ≥ 85%
Precision: ≥ 80%
Recall:    ≥ 80%
F1-Score:  ≥ 80%
```

### Yield Prediction
```
R²:   ≥ 0.75
RMSE: ≤ 500 kg/hectare
MAE:  ≤ 400 kg/hectare
```

### Academic Evaluation
✅ Suitable for Final-Year Projects  
✅ Research Publication Ready  
✅ Comprehensive Documentation  
✅ Reproducible & Scalable  

---

## 🚀 Deployment

### Docker (Optional)
```dockerfile
FROM python:3.10
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app/streamlit_app.py"]
```

### Local Deployment
```bash
python -m flask run  # For backend API
```

---

## 📚 Academic Details

### Suitable For
- Final-year engineering projects
- Capstone projects
- Research publications
- Hackathons and competitions

### Technologies Used
- **Deep Learning**: TensorFlow, Keras, PyTorch
- **ML**: Scikit-learn, XGBoost
- **Data Processing**: Pandas, NumPy, OpenCV
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Web Interface**: Streamlit
- **Backend**: Flask
- **Database**: MySQL/Firebase

### Project Complexity
- **Advanced**: ML pipelines, deep learning, recommendation systems
- **Production-Ready**: Error handling, logging, evaluation metrics
- **Scalable**: Modular design, efficient inference, batch processing
- **Academic**: Clear documentation, algorithms explained, reproducible

---

## 📝 Documentation

- **Code Comments**: Each function has docstrings
- **Type Hints**: All functions include type annotations
- **Examples**: Example usage in each module
- **Config**: Centralized configuration management

---

## 🐛 Troubleshooting

### Issue: Model not loading
```python
# Check if model file exists
from pathlib import Path
model_path = Path("models/disease_detection_model.h5")
assert model_path.exists(), "Model file not found"
```

### Issue: Out of memory
```python
# Reduce batch size in config.py
DISEASE_DETECTION_CONFIG["batch_size"] = 16  # from 32
```

### Issue: Low accuracy
```python
# Try different pre-trained model
detector = PlantDiseaseDetector(model_name="ResNet50")
# Or increase training epochs
DISEASE_DETECTION_CONFIG["epochs"] = 100
```

---

## 📞 Support & Contact

For questions or issues:
1. Check the documentation
2. Review example files
3. Check GitHub issues (if applicable)
4. Contact project maintainers

---

## 📄 License

This project is created for educational purposes.

---

## ✨ Features Roadmap

- [ ] LSTM for time-series yield prediction
- [ ] Firebase integration for data storage
- [ ] Mobile app deployment
- [ ] Multi-language support
- [ ] Real-time monitoring dashboard
- [ ] Weather API integration
- [ ] Pest detection module
- [ ] Soil health analysis

---

## 🎓 Academic Citation

If you use this project in your research, please cite:

```
Smart AgroAI: Integrated Plant Disease Detection and Crop Yield Prediction System
Final-Year Engineering Project (2026)
```

---

## 🌟 Key Highlights

✅ **Complete System**: Disease detection + Yield prediction + Recommendations  
✅ **Production Quality**: Error handling, logging, evaluation metrics  
✅ **Academic Grade**: Suitable for final-year projects and publication  
✅ **Practical**: Works with student-level hardware  
✅ **Scalable**: Modular design for easy extension  
✅ **User-Friendly**: Web interface with Streamlit  

---

## 🙏 Acknowledgments

- PlantVillage Dataset for disease classification
- TensorFlow and PyTorch communities
- Scikit-learn and XGBoost documentation
- Streamlit for the excellent web framework

---

**Built with ❤️ for Agriculture & AI**

Last Updated: January 2026
