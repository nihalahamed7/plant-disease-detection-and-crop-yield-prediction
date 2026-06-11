# SETUP GUIDE - Smart AgroAI

## ⚙️ Installation & Setup Instructions

### Step 1: Prerequisites
Ensure you have Python 3.8+ installed:
```bash
python --version
```

### Step 2: Create Virtual Environment

#### On Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### On Windows (Command Prompt):
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

#### On macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Installation may take 5-10 minutes. Common issues:**

- **GPU Support (Optional)**: For NVIDIA GPU acceleration:
  ```bash
  pip install tensorflow[and-cuda]
  ```

- **If installation fails**: Try installing one-by-one:
  ```bash
  pip install numpy pandas scikit-learn
  pip install tensorflow keras
  pip install torch torchvision
  pip install xgboost
  pip install streamlit flask
  ```

### Step 4: Verify Installation

```bash
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}')"
python -c "import torch; print(f'PyTorch {torch.__version__}')"
python -c "import xgboost as xgb; print(f'XGBoost {xgb.__version__}')"
```

### Step 5: Run Configuration Test

```bash
python config.py
```

Expected output:
```
========================================================================
SMART AGROAI - CONFIGURATION SUMMARY
========================================================================
Project Root: C:\minor project
Models Directory: C:\minor project\models
Data Directory: C:\minor project\data
...
```

---

## 🚀 Quick Start

### Option 1: Run Streamlit Web App (Recommended)

```bash
streamlit run app/streamlit_app.py
```

The app will open at: `http://localhost:8501`

**Features Available:**
- 📸 Upload and analyze leaf images
- 📊 Input crop data for yield prediction
- 💡 Get intelligent recommendations
- 📥 Download results as JSON

### Option 2: Run Individual Modules

#### Test Disease Detection:
```bash
python -m inference.disease_detection
```

#### Test Yield Prediction:
```bash
python -m inference.yield_prediction
```

#### Test Recommendations:
```bash
python -m inference.recommendation_engine
```

### Option 3: Train Models (Advanced)

#### Train Disease Detection Model:
```bash
python training/train_disease_detector.py
```

**Requirements:**
- Place training images in: `data/processed_images/train/`
- Structure: `train/disease_name/image.jpg`
- Recommended: 100+ images per disease

#### Train Yield Prediction Model:
```bash
python training/train_yield_predictor.py
```

**Requirements:**
- CSV file with crop data
- Path: `data/yield_data.csv`
- Required columns: `crop_type, soil_nitrogen, soil_phosphorus, soil_potassium, soil_ph, rainfall, temperature, humidity, historical_yield, yield_kg_per_hectare`

---

## 📂 Project Structure Reference

```
c:\minor project\
├── config.py                    # Central configuration
├── requirements.txt             # Dependencies
├── README.md                    # Full documentation
├── SETUP.md                     # This file
│
├── data/                        # Data directory
│   ├── raw_images/             # Original images
│   ├── processed_images/       # Preprocessed images
│   └── yield_data.csv          # Training data
│
├── models/                      # Trained models
│   ├── disease_detection_model.h5
│   └── yield_prediction_model.pkl
│
├── training/                    # Training scripts
│   ├── train_disease_detector.py
│   ├── train_yield_predictor.py
│   └── logs/                    # Training logs
│
├── inference/                   # Core modules
│   ├── disease_detection.py    # Module 1
│   ├── yield_prediction.py     # Module 2
│   └── recommendation_engine.py # Module 3
│
├── app/                         # Web interface
│   └── streamlit_app.py        # Streamlit UI
│
└── utils/                       # Utilities
    └── utilities.py            # Helper functions
```

---

## 📊 Sample Data Setup

### For Disease Detection:

1. Create directory structure:
```bash
mkdir data\processed_images\train
mkdir data\processed_images\val
```

2. Organize images (example):
```
data/processed_images/train/
├── Early_Blight/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── Late_Blight/
│   ├── image1.jpg
│   └── ...
└── ...
```

3. Download PlantVillage dataset:
   - Visit: https://github.com/spMohanty/PlantVillage-Dataset
   - Extract to `data/` directory

### For Yield Prediction:

1. Create `data/yield_data.csv` with format:
```csv
crop_type,soil_nitrogen,soil_phosphorus,soil_potassium,soil_ph,rainfall,temperature,humidity,historical_yield,yield_kg_per_hectare
rice,50,30,150,6.8,1200,28,70,5000,5200
wheat,60,25,140,7.0,600,22,65,4000,4100
corn,70,35,160,6.5,800,25,60,3500,3800
```

2. Training script will create sample data if none exists

---

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError: tensorflow"
**Solution:** Reinstall TensorFlow:
```bash
pip uninstall tensorflow -y
pip install tensorflow
```

### Issue: "CUDA not available"
**Solution:** Either install GPU drivers or use CPU-only (automatic fallback)

### Issue: "No images found in directory"
**Solution:** Ensure images are in: `data/processed_images/train/disease_name/image.jpg`

### Issue: "Port 8501 already in use" (Streamlit)
**Solution:** Use different port:
```bash
streamlit run app/streamlit_app.py --server.port 8502
```

### Issue: Memory error during training
**Solution:** Reduce batch size in `config.py`:
```python
DISEASE_DETECTION_CONFIG["batch_size"] = 16  # from 32
```

---

## 📈 Next Steps

1. **Prepare Data**: Organize images and crop data
2. **Train Models**: Run training scripts
3. **Test Locally**: Use Streamlit app
4. **Evaluate**: Check metrics in `training/logs/`
5. **Deploy**: Configure for production (Flask API or cloud)

---

## 📚 Resources

- **TensorFlow Documentation**: https://www.tensorflow.org/
- **Scikit-learn Guide**: https://scikit-learn.org/
- **Streamlit Docs**: https://docs.streamlit.io/
- **XGBoost Tutorial**: https://xgboost.readthedocs.io/

---

## ✅ Verification Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment created and activated
- [ ] All dependencies installed
- [ ] `python config.py` runs successfully
- [ ] `streamlit run app/streamlit_app.py` opens web interface
- [ ] Training/inference modules import without errors

---

## 🎓 Academic Use

For final-year projects:
1. Document all changes
2. Keep commit history
3. Prepare demo scripts
4. Test on sample data first
5. Generate evaluation reports
6. Create technical documentation

---

## 💬 Support

If you encounter issues:
1. Check the README.md for comprehensive documentation
2. Review example scripts in each module
3. Check logs in `training/logs/`
4. Verify data format and paths

---

**Ready to get started? Run this:**

```bash
streamlit run app/streamlit_app.py
```

Enjoy building Smart AgroAI! 🌾
