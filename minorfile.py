"""
Fix for PlantVillage Crop Detection
Properly extracts crop type from disease class labels
Author: Smart AgroAI Team
"""

import json
from pathlib import Path

def create_disease_config_plantvillage():
    """Create complete PlantVillage disease configuration with all crops and diseases."""
    
    config = {
        "dataset": "PlantVillage Dataset",
        "total_crops": 14,
        "total_diseases": 38,
        "description": "Complete PlantVillage dataset mapping with all crops and diseases",
        "crops": {
            "Apple": {
                "id": 0,
                "scientific_name": "Malus domestica",
                "diseases": {
                    "Apple___Apple_scab": {"id": 0, "severity": "High", "type": "fungal"},
                    "Apple___Black_rot": {"id": 1, "severity": "High", "type": "fungal"},
                    "Apple___Cedar_apple_rust": {"id": 2, "severity": "Medium", "type": "fungal"},
                    "Apple___healthy": {"id": 3, "severity": "None", "type": "healthy"}
                }
            },
            "Blueberry": {
                "id": 1,
                "scientific_name": "Vaccinium corymbosum",
                "diseases": {
                    "Blueberry___healthy": {"id": 4, "severity": "None", "type": "healthy"}
                }
            },
            "Cherry": {
                "id": 2,
                "scientific_name": "Prunus avium",
                "diseases": {
                    "Cherry_(including_sour)___Powdery_mildew": {"id": 5, "severity": "Medium", "type": "fungal"},
                    "Cherry_(including_sour)___healthy": {"id": 6, "severity": "None", "type": "healthy"}
                }
            },
            "Corn": {
                "id": 3,
                "scientific_name": "Zea mays",
                "diseases": {
                    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot": {"id": 7, "severity": "High", "type": "fungal"},
                    "Corn_(maize)___Common_rust": {"id": 8, "severity": "Medium", "type": "fungal"},
                    "Corn_(maize)___Northern_Leaf_Blight": {"id": 9, "severity": "High", "type": "fungal"},
                    "Corn_(maize)___healthy": {"id": 10, "severity": "None", "type": "healthy"}
                }
            },
            "Grape": {
                "id": 4,
                "scientific_name": "Vitis vinifera",
                "diseases": {
                    "Grape___Black_rot": {"id": 11, "severity": "High", "type": "fungal"},
                    "Grape___Esca_(Black_Measles)": {"id": 12, "severity": "Critical", "type": "fungal"},
                    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {"id": 13, "severity": "High", "type": "fungal"},
                    "Grape___healthy": {"id": 14, "severity": "None", "type": "healthy"}
                }
            },
            "Orange": {
                "id": 5,
                "scientific_name": "Citrus sinensis",
                "diseases": {
                    "Orange___Haunglongbing_(Citrus_greening)": {"id": 15, "severity": "Critical", "type": "bacterial"}
                }
            },
            "Peach": {
                "id": 6,
                "scientific_name": "Prunus persica",
                "diseases": {
                    "Peach___Bacterial_spot": {"id": 16, "severity": "Medium", "type": "bacterial"},
                    "Peach___healthy": {"id": 17, "severity": "None", "type": "healthy"}
                }
            },
            "Pepper": {
                "id": 7,
                "scientific_name": "Capsicum annuum",
                "diseases": {
                    "Pepper,_bell___Bacterial_spot": {"id": 18, "severity": "Medium", "type": "bacterial"},
                    "Pepper,_bell___healthy": {"id": 19, "severity": "None", "type": "healthy"}
                }
            },
            "Potato": {
                "id": 8,
                "scientific_name": "Solanum tuberosum",
                "diseases": {
                    "Potato___Early_blight": {"id": 20, "severity": "High", "type": "fungal"},
                    "Potato___Late_blight": {"id": 21, "severity": "Critical", "type": "fungal"},
                    "Potato___healthy": {"id": 22, "severity": "None", "type": "healthy"}
                }
            },
            "Raspberry": {
                "id": 9,
                "scientific_name": "Rubus idaeus",
                "diseases": {
                    "Raspberry___healthy": {"id": 23, "severity": "None", "type": "healthy"}
                }
            },
            "Soybean": {
                "id": 10,
                "scientific_name": "Glycine max",
                "diseases": {
                    "Soybean___healthy": {"id": 24, "severity": "None", "type": "healthy"}
                }
            },
            "Squash": {
                "id": 11,
                "scientific_name": "Cucurbita maxima",
                "diseases": {
                    "Squash___Powdery_mildew": {"id": 25, "severity": "Medium", "type": "fungal"}
                }
            },
            "Strawberry": {
                "id": 12,
                "scientific_name": "Fragaria ananassa",
                "diseases": {
                    "Strawberry___Leaf_scorch": {"id": 26, "severity": "Medium", "type": "fungal"},
                    "Strawberry___healthy": {"id": 27, "severity": "None", "type": "healthy"}
                }
            },
            "Tomato": {
                "id": 13,
                "scientific_name": "Solanum lycopersicum",
                "diseases": {
                    "Tomato___Bacterial_spot": {"id": 28, "severity": "Medium", "type": "bacterial"},
                    "Tomato___Early_blight": {"id": 29, "severity": "High", "type": "fungal"},
                    "Tomato___Late_blight": {"id": 30, "severity": "Critical", "type": "fungal"},
                    "Tomato___Leaf_Mold": {"id": 31, "severity": "Medium", "type": "fungal"},
                    "Tomato___Septoria_leaf_spot": {"id": 32, "severity": "Medium", "type": "fungal"},
                    "Tomato___Spider_mites_Two-spotted_spider_mite": {"id": 33, "severity": "High", "type": "pest"},
                    "Tomato___Target_Spot": {"id": 34, "severity": "Medium", "type": "fungal"},
                    "Tomato___Tomato_mosaic_virus": {"id": 35, "severity": "High", "type": "viral"},
                    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {"id": 36, "severity": "High", "type": "viral"},
                    "Tomato___healthy": {"id": 37, "severity": "None", "type": "healthy"}
                }
            }
        }
    }
    
    return config

def save_config(config, output_path="data/disease_config_plantvillage.json"):
    """Save configuration to JSON file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✅ Configuration saved to {output_path}")

def extract_crop_from_disease(disease_name, config):
    """
    Extract crop type from PlantVillage disease class name.
    
    PlantVillage format: "Crop___Disease" or "Crop_(modifier)___Disease"
    Examples:
        - "Tomato___Early_blight" -> "Tomato"
        - "Corn_(maize)___Common_rust" -> "Corn"
        - "Pepper,_bell___Bacterial_spot" -> "Pepper"
    """
    
    if not isinstance(disease_name, str):
        return "Unknown"
    
    # Handle PlantVillage format with ___
    if "___" in disease_name:
        crop_part = disease_name.split("___")[0]
        
        # Remove modifiers
        crop_part = crop_part.replace("_(maize)", "").replace(",_bell", "").replace("_(including_sour)", "")
        
        # Match against config crops
        for crop in config.get("crops", {}).keys():
            if crop.lower() == crop_part.lower() or crop_part.lower() in crop.lower():
                return crop
    
    # Fallback: search through all crops for exact match
    for crop, crop_data in config.get("crops", {}).items():
        if disease_name in crop_data.get("diseases", {}):
            return crop
    
    return "Unknown"

def get_disease_severity(disease_name, crop_name, config):
    """Get severity level for detected disease."""
    try:
        return config["crops"][crop_name]["diseases"][disease_name].get("severity", "Unknown")
    except:
        return "Unknown"

# Main execution
if __name__ == "__main__":
    print("🌾 Smart AgroAI - PlantVillage Configuration Setup")
    print("=" * 60)
    
    # Create configuration
    print("\n[*] Creating PlantVillage disease configuration...")
    config = create_disease_config_plantvillage()
    print(f"✅ Created config with {config['total_crops']} crops and {config['total_diseases']} diseases")
    
    # Save configuration
    print("\n[*] Saving configuration file...")
    save_config(config)
    
    # Test crop extraction
    print("\n[*] Testing crop extraction...")
    test_diseases = [
        "Tomato___Early_blight",
        "Corn_(maize)___Common_rust",
        "Pepper,_bell___Bacterial_spot",
        "Apple___Apple_scab",
        "Potato___Late_blight"
    ]
    
    for disease in test_diseases:
        crop = extract_crop_from_disease(disease, config)
        severity = get_disease_severity(disease, crop, config)
        print(f"  {disease} -> Crop: {crop}, Severity: {severity}")
    
    print("\n" + "=" * 60)
    print("✅ Setup complete! Configuration is ready to use.")
    print("\nNext steps:")
    print("1. The disease_config_plantvillage.json has been created")
    print("2. Update streamlit_app.py to use the crop extraction function")
    print("3. Run: streamlit run app/streamlit_app.py")
