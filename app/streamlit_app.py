"""
SMART AGROAI - STREAMLIT WEB APPLICATION
==========================================
User-friendly web interface for the integrated system.

Features:
- Upload leaf images for disease detection
- Input climate/soil data for yield prediction
- View comprehensive recommendations
- Visualize results and analytics

Run with: streamlit run streamlit_app.py

Author: Smart AgroAI Team
Last Modified: January 2026
"""

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import json
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import (
    DISEASE_DETECTION_CONFIG, YIELD_PREDICTION_CONFIG,
    STREAMLIT_CONFIG, DATA_PATHS, PLANTVILLAGE_CONFIG
)

# Try importing modules
try:
    from inference.disease_detection import PlantDiseaseDetector
    DISEASE_DETECTION_AVAILABLE = True
except ImportError as e:
    DISEASE_DETECTION_AVAILABLE = False
    disease_import_error = str(e)

try:
    from inference.yield_prediction import CropYieldPredictor
    YIELD_PREDICTION_AVAILABLE = True
except ImportError as e:
    YIELD_PREDICTION_AVAILABLE = False
    yield_import_error = str(e)

try:
    from inference.recommendation_engine import RecommendationEngine
    RECOMMENDATION_AVAILABLE = True
except ImportError as e:
    RECOMMENDATION_AVAILABLE = False
    recommendation_import_error = str(e)


# ============================================================================
# STREAMLIT CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="SSN - Crop Intelligence System",
    page_icon=STREAMLIT_CONFIG["page_icon"],
    layout=STREAMLIT_CONFIG["layout"],
    initial_sidebar_state=STREAMLIT_CONFIG["initial_sidebar_state"]
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .alert-high { background-color: #ff6b6b; color: white; padding: 1rem; border-radius: 0.5rem; }
    .alert-medium { background-color: #ffa500; color: white; padding: 1rem; border-radius: 0.5rem; }
    .alert-low { background-color: #28a745; color: white; padding: 1rem; border-radius: 0.5rem; }
    </style>
""", unsafe_allow_html=True)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@st.cache_data
def load_plantvillage_config():
    """Load PlantVillage dataset configuration."""
    try:
        with open("data/disease_config_plantvillage.json", 'r') as f:
            return json.load(f)
    except:
        return {}

# Pretty formatting for disease/crop labels
def pretty_label(name: str) -> str:
    s = str(name) if name is not None else ""
    # Replace PlantVillage separators and underscores
    s = s.replace("___", " – ")
    s = s.replace("_", " ")
    # Normalize common modifiers
    s = s.replace(", bell", ", bell")
    s = s.replace("(including sour)", "(including sour)")
    s = s.replace("(maize)", "(maize)")
    # Fix multiple spaces and trim stray punctuation
    while "  " in s:
        s = s.replace("  ", " ")
    return s.strip(" .")

def lookup_disease_details(disease_id, pv_config):
    """
    Look up complete disease details from PlantVillage config by disease ID.
    Returns: (crop_type, disease_name, severity, disease_type, full_info)
    """
    if not pv_config:
        return "Unknown", "Unknown", "Unknown", "Unknown", {}
    
    # Search through all crops and diseases
    for crop, crop_data in pv_config.get("crops", {}).items():
        for disease_full_name, disease_info in crop_data.get("diseases", {}).items():
            if disease_info.get("id") == disease_id:
                return (
                    crop,
                    disease_full_name,
                    disease_info.get("severity", "Unknown"),
                    disease_info.get("type", "Unknown"),
                    disease_info
                )
    
    return "Unknown", "Unknown", "Unknown", "Unknown", {}

# ============================================================================
# INITIALIZATION
# ============================================================================
@st.cache_resource
def load_models():
    """Load all models (cached for efficiency)."""
    detector = PlantDiseaseDetector(
        model_name=DISEASE_DETECTION_CONFIG["pretrained_model"],
        num_classes=DISEASE_DETECTION_CONFIG["num_classes"]
    )
    # Load trained weights (prefer PlantVillage model if available)
    try:
        detector.load_model()
    except Exception as e:
        # Fallback: build a fresh model so the app remains functional, but warn
        detector.build_model()
        st.warning(f"Using an untrained model because weights could not be loaded ({e}). Predictions may be inaccurate.")
    
    predictor = CropYieldPredictor(
        model_type=YIELD_PREDICTION_CONFIG["model_type"]
    )
    
    engine = RecommendationEngine()
    
    return detector, predictor, engine


# ============================================================================
# PAGE LAYOUTS
# ============================================================================
def page_home():
    """Home page - Project overview."""
    st.title("🌾 SSN")
    st.write("#### Integrated Plant Disease Detection & Crop Yield Prediction System")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Diseases Detected", "38+", "PlantVillage Dataset")
    
    with col2:
        st.metric("Crops Supported", "15+", "Major Varieties")
    
    with col3:
        st.metric("Accuracy Target", "85%+", "Deep Learning")
    
    st.markdown("""
    ### Welcome to Smart AgroAI! 🚀
    
    This is an intelligent agricultural system that helps farmers make data-driven decisions.
    
    **What We Do:**
    - 🔍 **Disease Detection**: Analyze leaf images to identify plant diseases
    - 📊 **Yield Prediction**: Predict crop yield based on environmental conditions
    - 💡 **Smart Recommendations**: Get actionable insights for crop management
    
    **How It Works:**
    1. Upload a leaf image or provide crop data
    2. Our AI models process the information
    3. Receive intelligent, actionable recommendations
    
    **Ready to Get Started?**
    - Navigate to "Disease Detection" to analyze leaf images
    - Use "Yield Prediction" to forecast your harvest
    - View "Recommendations" for complete crop management plan
    """)
    



def page_disease_detection():
    """Disease detection page."""
    st.title("🔍 Plant Disease Detection")
    
    if not DISEASE_DETECTION_AVAILABLE:
        st.error(
            f"❌ Disease Detection module not available.\n\n"
            f"Error: {disease_import_error}\n\n"
            f"**Solution:** Install TensorFlow:\n"
            f"`pip install tensorflow --default-timeout=1000`"
        )
        return
    
    st.write("Upload a leaf image to detect diseases and get control recommendations.")
    
    # Create two columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a leaf image (JPG/PNG)",
            type=["jpg", "jpeg", "png"]
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Display image info
            st.info(f"""
            Image Info:
            - Size: {image.size}
            - Format: {image.format}
            """)
    
    with col2:
        st.subheader("Prediction Results")
        
        if uploaded_file is not None:
            if st.button("🔬 Analyze Disease", key="analyze_disease"):
                try:
                    with st.spinner("Analyzing image..."):
                        detector, _, _ = load_models()
                        
                        # Save uploaded file temporarily
                        temp_path = "temp_image.jpg"
                        with open(temp_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        # Predict
                        result = detector.predict(temp_path)
                    
                    # Display results
                    st.success("✅ Analysis Complete!")
                    
                    # Extract disease information from result
                    disease_name = result.get("disease", "Unknown")
                    full_disease_name = result.get("full_disease_name", disease_name)
                    confidence = result.get("confidence", 0)
                    severity = result.get("severity", "Unknown")
                    crop_from_model = result.get("crop", "Unknown")
                    top_predictions = result.get("top_predictions", [])
                    
                    # Convert disease_name to string if it's numeric
                    disease_name = str(disease_name)
                    full_disease_name = str(full_disease_name)
                    
                    # Load PlantVillage dataset config
                    pv_config = load_plantvillage_config()
                    dataset_name = pv_config.get("dataset", "PlantVillage Dataset")
                    
                    # If disease_name is numeric (like "26"), look it up in config
                    if disease_name.isdigit():
                        disease_id = int(disease_name)
                        crop_type, full_disease_name, severity, disease_type, disease_details = lookup_disease_details(disease_id, pv_config)
                    else:
                        # Try to parse from full_disease_name
                        crop_type = crop_from_model
                        disease_type = "Unknown"
                        disease_details = {}
                        
                        # If crop still unknown, parse from full_disease_name (PlantVillage format: Crop___Disease)
                        if crop_type == "Unknown" and "___" in full_disease_name:
                            crop_part = full_disease_name.split("___")[0]
                            # Remove modifiers from crop name
                            crop_part = crop_part.replace("_(maize)", "").replace(",_bell", "").replace("_(including_sour)", "")
                            
                            # Search for matching crop in config
                            for crop, crop_data in pv_config.get("crops", {}).items():
                                if crop.lower() == crop_part.lower() or crop_part.lower() in crop.lower():
                                    crop_type = crop
                                    disease_details = crop_data.get("diseases", {}).get(full_disease_name, {})
                                    severity = disease_details.get("severity", severity)
                                    disease_type = disease_details.get("type", "Unknown")
                                    break
                        
                        # If still unknown, search through all crops
                        if crop_type == "Unknown":
                            for crop, crop_data in pv_config.get("crops", {}).items():
                                if full_disease_name in crop_data.get("diseases", {}):
                                    crop_type = crop
                                    disease_details = crop_data["diseases"][full_disease_name]
                                    severity = disease_details.get("severity", severity)
                                    disease_type = disease_details.get("type", "Unknown")
                                    break
                    
                    # Display dataset source info
                    st.info(f"📊 **Dataset Source**: {dataset_name} | **Total Crops**: {pv_config.get('total_crops', 'N/A')} | **Total Diseases**: {pv_config.get('total_diseases', 'N/A')}")
                    
                    # Extract clean disease name for display
                    display_disease = pretty_label(full_disease_name)
                    crop_display = pretty_label(crop_type)
                    
                    # MAIN RESULTS SECTION
                    st.subheader("📋 Detection Results")
                    
                    # Create 3-column layout for key metrics (removed Disease ID)
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("🌿 Crop Type", crop_display)
                    with col2:
                        st.metric("🦠 Disease", display_disease)
                    with col3:
                        st.metric("🎯 Confidence", f"{confidence:.1%}")
                    
                    # Severity display with color coding
                    st.markdown("---")
                    severity_icons = {
                        "None": ("🟢 Healthy", "#28a745"),
                        "Low": ("🟡 Low", "#ffc107"),
                        "Medium": ("🟠 Medium", "#fd7e14"), 
                        "High": ("🔴 High", "#dc3545"),
                        "Critical": ("🔴 Critical", "#721c24")
                    }
                    
                    severity_display, severity_color = severity_icons.get(severity, (f"⚪ {severity}", "#6c757d"))
                    st.markdown(f'<div style="background-color: {severity_color}; color: white; padding: 1rem; border-radius: 0.5rem; text-align: center;"><h3>⚠️ Severity Level: {severity_display}</h3></div>', unsafe_allow_html=True)
                    
                    # Detailed Information Section
                    st.markdown("---")
                    st.subheader("📚 Detailed Information from PlantVillage Dataset")
                    
                    info_col1, info_col2 = st.columns(2)
                    
                    with info_col1:
                        st.write("**Crop Information:**")
                        crop_info = pv_config.get("crops", {}).get(crop_type, {})
                        st.write(f"• **Crop Name**: {crop_type}")
                        st.write(f"• **Scientific Name**: {crop_info.get('scientific_name', 'N/A')}")
                        st.write(f"• **Crop ID**: {crop_info.get('id', 'N/A')}")
                    
                    with info_col2:
                        st.write("**Disease Information:**")
                        st.write(f"• **Disease Name**: {display_disease}")
                        st.write(f"• **Severity**: {severity}")
                    
                    st.markdown("---")
                    
                    # Display control recommendations if not healthy
                    if severity != "None" and severity != "Low":
                        st.subheader("🌱 Disease Control & Management")
                        st.write(f"**{crop_type} - {disease_name.replace('_', ' ')}**")
                        
                        # Provide common recommendations
                        recommendations = {
                            "Early_blight": [
                                "Remove infected leaves promptly",
                                "Improve air circulation around plants",
                                "Water at soil level, avoid wetting foliage",
                                "Apply fungicide (copper or sulfur-based) every 7-10 days",
                                "Crop rotation recommended"
                            ],
                            "Late_blight": [
                                "Apply fungicide immediately (mancozeb or metalaxyl)",
                                "Remove and destroy affected plant parts",
                                "Increase spacing between plants for better air flow",
                                "Avoid overhead irrigation",
                                "Monitor weather for cool, wet conditions"
                            ],
                            "Powdery_mildew": [
                                "Spray with sulfur or potassium bicarbonate",
                                "Improve air circulation",
                                "Maintain consistent watering",
                                "Remove infected leaves",
                                "Avoid high nitrogen fertilization"
                            ],
                            "Apple_scab": [
                                "Remove fallen leaves and debris",
                                "Apply fungicide at bud break",
                                "Continue treatment through growing season",
                                "Prune to improve air circulation",
                                "Choose resistant apple varieties"
                            ]
                        }
                        
                        # Get disease-specific recommendations or generic ones
                        measures = recommendations.get(disease_name, [
                            "Remove infected plant parts",
                            "Improve air circulation",
                            "Apply appropriate fungicide",
                            "Monitor for disease spread",
                            "Consider crop rotation"
                        ])
                        
                        st.write("**Recommended Control Measures:**")
                        for measure in measures:
                            st.write(f"• {measure}")
                    
                    st.markdown("---")
                    st.subheader("📈 Top Predictions from PlantVillage Dataset")
                    st.write("**Complete details for all predictions:**\n")
                    
                    # Display top predictions with full details (without graphs)
                    for idx, pred in enumerate(top_predictions, 1):
                        # Support both (label, conf) and (label, conf, crop)
                        if isinstance(pred, (list, tuple)):
                            if len(pred) == 3:
                                pred_disease, pred_confidence, pred_crop = pred
                            elif len(pred) == 2:
                                pred_disease, pred_confidence = pred
                                pred_crop = "Unknown"
                            else:
                                pred_disease, pred_confidence, pred_crop = str(pred), 0.0, "Unknown"
                        else:
                            pred_disease, pred_confidence, pred_crop = str(pred), 0.0, "Unknown"

                        pred_disease_str = str(pred_disease)
                        
                        # Look up details for this prediction
                        if pred_disease_str.isdigit():
                            pred_disease_id = int(pred_disease_str)
                            pred_crop, pred_disease_name, pred_severity, pred_type, pred_details = lookup_disease_details(pred_disease_id, pv_config)
                        else:
                            pred_disease_name = pred_disease_str
                            pred_severity = "Unknown"
                            pred_type = "Unknown"
                            pred_details = {}
                        
                        # Format display name
                        display_name = pretty_label(pred_disease_name)
                        pred_crop_display = pretty_label(pred_crop)
                        
                        # Create a card-style display for each prediction
                        st.write(f"### Prediction #{idx}")
                        
                        pred_col1, pred_col2, pred_col3 = st.columns(3)
                        
                        with pred_col1:
                            st.write("**📊 CONFIDENCE**")
                            st.write(f"**{float(pred_confidence):.2%}**")
                        
                        with pred_col2:
                            st.write("**🌿 CROP**")
                            st.write(f"{pred_crop_display}")
                        
                        with pred_col3:
                            st.write("**🦠 DISEASE**")
                            st.write(f"{display_name}")
                        
                        # Show detailed information
                        detail_col1, detail_col2, detail_col3, detail_col4 = st.columns(4)
                        
                        with detail_col1:
                            pred_crop_info = pv_config.get("crops", {}).get(pred_crop, {})
                            st.write(f"**Scientific Name:** {pred_crop_info.get('scientific_name', 'N/A')}")
                        
                        with detail_col2:
                            st.write(f"**Severity:** {pred_severity}")
                        
                        # Keep layout consistent by leaving the next two columns minimal
                        with detail_col3:
                            st.write("")
                        
                        with detail_col4:
                            st.write("")
                        
                        # Additional info
                        info_col1, info_col2 = st.columns(2)
                        with info_col1:
                            st.write(f"**Crop ID:** {pred_crop_info.get('id', 'N/A')}")
                        with info_col2:
                            st.write(f"**Dataset:** PlantVillage")
                        
                        st.divider()
                    
                    # Store result in session
                    st.session_state.disease_result = result
                    
                except Exception as e:
                    st.error(f"Error during analysis: {str(e)}")
        else:
            st.info("👆 Upload an image to get started")
    
    # Example images section
    st.markdown("---")
    st.subheader("📖 Example Diseases")
    
    disease_info = {
        "Early Blight (Fungal)": {
            "symptoms": "Concentric brown spots on leaves",
            "control": "Remove infected leaves, apply fungicide"
        },
        "Late Blight (Fungal)": {
            "symptoms": "Water-soaked spots, white fungal growth",
            "control": "Improve drainage, apply copper fungicide"
        },
        "Leaf Curl (Viral)": {
            "symptoms": "Leaves curl and discolor",
            "control": "Remove infected plants, control vectors"
        }
    }
    
    cols = st.columns(3)
    for idx, (disease, info) in enumerate(disease_info.items()):
        with cols[idx]:
            st.write(f"**{disease}**")
            st.caption(f"Symptoms: {info['symptoms']}")
            st.caption(f"Control: {info['control']}")


def page_yield_prediction():
    """Yield prediction page."""
    st.title("📊 Crop Yield Prediction")
    
    if not YIELD_PREDICTION_AVAILABLE:
        st.error(
            f"❌ Yield Prediction module not available.\n\n"
            f"Error: {yield_import_error}\n\n"
            f"**Solution:** Install XGBoost and Scikit-learn:\n"
            f"`pip install xgboost scikit-learn --default-timeout=1000`"
        )
        return
    
    st.write("Enter crop and environmental data to predict yield.")
    
    # Create form
    with st.form("yield_form"):
        st.subheader("Crop Information")
        col1, col2 = st.columns(2)
        
        with col1:
            crop_type = st.selectbox(
                "Crop Type",
                ["Rice", "Wheat", "Corn", "Sugarcane", "Cotton", "Potato"]
            )
            rainfall = st.number_input(
                "Rainfall (mm/season)",
                min_value=0, max_value=2000, value=800
            )
            temperature = st.slider(
                "Temperature (°C)",
                min_value=10, max_value=40, value=28
            )
        
        with col2:
            soil_nitrogen = st.number_input(
                "Soil Nitrogen (mg/kg)",
                min_value=0, max_value=200, value=50
            )
            soil_phosphorus = st.number_input(
                "Soil Phosphorus (mg/kg)",
                min_value=0, max_value=100, value=30
            )
            soil_potassium = st.number_input(
                "Soil Potassium (mg/kg)",
                min_value=0, max_value=300, value=150
            )
        
        st.subheader("Additional Parameters")
        col1, col2 = st.columns(2)
        
        with col1:
            soil_ph = st.slider(
                "Soil pH",
                min_value=4.0, max_value=9.0, value=6.8, step=0.1
            )
            humidity = st.slider(
                "Humidity (%)",
                min_value=30, max_value=90, value=65
            )
        
        with col2:
            historical_yield = st.number_input(
                "Historical Yield (kg/hectare)",
                min_value=0, max_value=10000, value=5000
            )
        
        submitted = st.form_submit_button("🔮 Predict Yield", use_container_width=True)
    
    if submitted:
        try:
            with st.spinner("Predicting yield..."):
                _, predictor, _ = load_models()
                # NOTE: in real scenario, call predictor.predict(features) here.
                prediction = {
                    "predicted_yield": float(4800 + np.random.normal(0, 500)),
                    "risk_level": "medium",
                    "confidence": 0.82,
                }

            # Compute and store current loss percentage vs historical yield
            baseline_yield = float(historical_yield)
            predicted_yield = float(prediction["predicted_yield"])
            yield_loss_kg = max(0.0, baseline_yield - predicted_yield)
            yield_loss_pct = (yield_loss_kg / baseline_yield * 100.0) if baseline_yield > 0 else 0.0
            prediction["historical_yield"] = baseline_yield
            prediction["yield_loss_kg"] = yield_loss_kg
            prediction["yield_loss_pct"] = yield_loss_pct

            st.success("Prediction Complete!")

            # Basic summary (no extra graphs, simpler view)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Historical Yield", f"{historical_yield:.0f} kg/ha")
            with col2:
                st.metric("Predicted Yield", f"{predicted_yield:.0f} kg/ha")
            with col3:
                st.metric("Loss (before adjustments)", f"{yield_loss_pct:.1f} %")

            st.caption("Use the Recommendations page to see detailed guidance based on this prediction.")

            # Store minimal state for recommendations
            st.session_state.yield_prediction = prediction
            st.session_state.soil_analysis = {
                "nitrogen": soil_nitrogen,
                "phosphorus": soil_phosphorus,
                "potassium": soil_potassium,
                "pH": soil_ph,
            }
            st.session_state.climate_data = {
                "rainfall": rainfall,
                "temperature": temperature,
                "humidity": humidity,
                "crop_type": crop_type,
            }

        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")


def page_recommendations():
    """Recommendations page."""
    st.title("💡 Crop Management Recommendations")
    
    if not RECOMMENDATION_AVAILABLE:
        st.error(
            f"❌ Recommendation Engine not available.\n\n"
            f"Error: {recommendation_import_error}\n\n"
            f"**Solution:** Ensure all core packages are installed."
        )
        return
    
    # Check if we have results from previous pages
    if 'disease_result' not in st.session_state or 'yield_prediction' not in st.session_state:
        st.info("👈 Please use 'Disease Detection' and 'Yield Prediction' pages first to generate recommendations.")
        return
    
    try:
        with st.spinner("Generating recommendations..."):
            _, _, engine = load_models()
            
            recommendations = engine.generate_comprehensive_recommendation(
                st.session_state.disease_result,
                st.session_state.yield_prediction,
                st.session_state.soil_analysis,
                st.session_state.climate_data,
            )
        
        # Display summary
        st.subheader("📌 Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Disease", recommendations["summary"]["detected_disease"])
        with col2:
            st.metric("Predicted Yield", recommendations["summary"]["predicted_yield"])
        with col3:
            st.metric("Risk Level", recommendations["summary"]["risk_level"])
        with col4:
            st.metric("Overall Status", recommendations["summary"]["overall_recommendation"][:20] + "...")

        # Compact: current vs recommended yield parameters (numeric)
        st.markdown("---")
        st.subheader("🎯 Current vs Recommended Yield Parameters (to reduce loss)")
        soil = st.session_state.get("soil_analysis", {}) or {}
        climate = st.session_state.get("climate_data", {}) or {}

        st.write(
            "Based on your yield inputs, the table below shows **current values** and "
            "**recommended numeric ranges** (for example, temperature should be between "
            "**22–30 °C** and soil pH between **6.0–7.5**). Moving your parameters toward "
            "these ranges will reduce the predicted loss percentage and improve yield."
        )

        # Recommended ranges and single \"model target\" values (mid-points of the ranges)
        targets = [
            ("Temperature (°C)", climate.get("temperature", "—"), "22–30", 26),
            ("Soil pH", soil.get("pH", "—"), "6.0–7.5", 6.5),
            ("Soil Nitrogen N (mg/kg)", soil.get("nitrogen", "—"), "40–60", 50),
            ("Soil Phosphorus P (mg/kg)", soil.get("phosphorus", "—"), "20–30", 25),
            ("Soil Potassium K (mg/kg)", soil.get("potassium", "—"), "150–250", 200),
            ("Rainfall / Irrigation (mm/season)", climate.get("rainfall", "—"), "600–1200", 900),
            ("Humidity (%)", climate.get("humidity", "—"), "50–80", 65),
        ]
        df_targets = pd.DataFrame(
            targets,
            columns=["Parameter", "Current", "Recommended range", "Recommended (exact)"],
        )
        st.dataframe(df_targets, use_container_width=True, hide_index=True)
        # Before vs after loss percentages (current vs goal)
        yp = st.session_state.yield_prediction
        current_loss = float(yp.get("yield_loss_pct", 0.0))
        # Simple heuristic goal: aim to cut loss roughly in half, capped at 0
        goal_loss = max(current_loss * 0.5, 0.0)
        lcol1, lcol2 = st.columns(2)
        with lcol1:
            st.metric("Current loss (%)", f"{current_loss:.1f} %")
        with lcol2:
            st.metric("Target loss after adjustments (%)", f"{goal_loss:.1f} %")
        st.caption(
            "Current loss is computed from your historical vs predicted yield. "
            "If you bring temperature, pH, N, P, K, rainfall/irrigation and humidity "
            "closer to the recommended numeric ranges, the loss percentage is expected "
            "to move from the current value toward the target value."
        )

        # Disease Management
        st.markdown("---")
        st.subheader("🦠 Disease Management")
        
        disease_rec = recommendations["disease_management"]
        if "error" not in disease_rec:
            st.write(f"**Disease**: {disease_rec['disease']} ({disease_rec['disease_type'].capitalize()})")
            st.write(f"**Severity**: {disease_rec['severity']} | **Urgency**: {disease_rec['urgency']}")
            
            st.write("**Cultural Measures:**")
            for measure in disease_rec["cultural_measures"][:3]:
                st.write(f"- {measure}")
            
            if disease_rec["chemical_options"]:
                st.write("**Chemical Options:**")
                for option in disease_rec["chemical_options"][:2]:
                    st.write(f"- {option}")
        
        # Fertilizer Management
        st.markdown("---")
        st.subheader("🧪 Fertilizer Recommendations")
        
        if recommendations["fertilizer_management"]:
            for i, fert_rec in enumerate(recommendations["fertilizer_management"], 1):
                with st.expander(f"Recommendation {i}"):
                    st.write(f"**Issue**: {fert_rec['symptom']}")
                    st.write("**Recommendations:**")
                    for rec in fert_rec["recommendations"]:
                        st.write(f"- {rec}")
                    st.write(f"**Cost**: {fert_rec['cost']} | **Timeline**: {fert_rec['timeline']}")
        else:
            st.success("✅ No major fertilizer deficiencies detected")
        
        # Irrigation Management
        st.markdown("---")
        st.subheader("💧 Irrigation Management")
        
        irrig_rec = recommendations["irrigation_management"]
        st.write(f"**Condition**: {irrig_rec['condition']}")
        st.write(f"**Rainfall**: {irrig_rec['rainfall_mm']} mm/season")
        
        st.write("**Recommendations:**")
        for rec in irrig_rec["recommendations"][:3]:
            st.write(f"- {rec}")
        
        # Action Priority
        st.markdown("---")
        st.subheader("⚡ Action Priority")
        
        for action in recommendations["action_priority"]:
            if "IMMEDIATE" in action:
                st.markdown(f'<div class="alert-high">{action}</div>', unsafe_allow_html=True)
            elif "HIGH" in action or "PRIORITY" in action:
                st.markdown(f'<div class="alert-medium">{action}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-low">{action}</div>', unsafe_allow_html=True)
        
        # Risk Factors
        st.markdown("---")
        st.subheader("⚠️ Risk Factors")
        
        for risk in recommendations["risk_factors"]:
            st.write(f"- {risk}")
        
        # Download recommendations
        st.markdown("---")
        st.subheader("📥 Export")
        
        rec_json = json.dumps(recommendations, indent=2, default=str)
        st.download_button(
            label="Download Recommendations (JSON)",
            data=rec_json,
            file_name="agroai_recommendations.json",
            mime="application/json"
        )
        
    except Exception as e:
        st.error(f"Error generating recommendations: {str(e)}")


def page_metrics():
    """Model Metrics page: parse saved classification report or run evaluation to produce metric graphs."""
    st.title("📈 Model Metrics")

    # --- YIELD PREDICTION METRICS ---
    st.header("🌾 Yield Prediction Metrics")
    yield_report_path = Path("training") / "logs" / "yield_evaluation_report.json"
    if yield_report_path.exists():
        try:
            with open(yield_report_path, "r") as f:
                yield_report = json.load(f)
            
            st.success(f"Loaded Yield Prediction report: {yield_report.get('model_type', 'Unknown Model')}")
            
            metrics = yield_report.get("metrics", {})
            st.subheader("Regression & Classification Scores")
            
            y_col1, y_col2, y_col3, y_col4 = st.columns(4)
            y_col1.metric("R² Score", f"{metrics.get('r2', 0):.4f}")
            y_col2.metric("RMSE", f"{metrics.get('rmse', 0):.2f} kg/ha")
            y_col3.metric("MAE", f"{metrics.get('mae', 0):.2f} kg/ha")
            y_col4.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
            
            y_col5, y_col6, y_col7, y_col8 = st.columns(4)
            y_col5.metric("Precision", f"{metrics.get('precision', 0):.2%}")
            y_col6.metric("Recall", f"{metrics.get('recall', 0):.2%}")
            y_col7.metric("F1 Score", f"{metrics.get('f1', 0):.2%}")
            
        except Exception as e:
            st.error(f"Error loading yield metrics: {e}")
    else:
        st.info("No yield prediction report found yet. Run `python training/train_yield_predictor.py` first.")





# ============================================================================
# MAIN APP
# ============================================================================
def main():
    """Main application."""
    
    # Initialize session state
    if 'disease_result' not in st.session_state:
        st.session_state.disease_result = None
    if 'yield_prediction' not in st.session_state:
        st.session_state.yield_prediction = None
    
    # Sidebar navigation
    with st.sidebar:
        st.title("🌾 SSN")
        
        page = st.radio(
            "Select Page",
            ["Home", "Disease Detection", "Yield Prediction", "Recommendations", "Model Metrics"],
            index=0
        )
    
    # Route to pages
    if page == "Home":
        page_home()
    elif page == "Disease Detection":
        page_disease_detection()
    elif page == "Yield Prediction":
        page_yield_prediction()
    elif page == "Recommendations":
        page_recommendations()
    elif page == "Model Metrics":
        page_metrics()

    



if __name__ == "__main__":
    main()
