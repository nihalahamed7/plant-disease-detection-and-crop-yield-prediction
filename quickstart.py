#!/usr/bin/env python3
"""
SMART AGROAI - QUICK START SCRIPT
===================================
Run this script to get started with Smart AgroAI

Author: Smart AgroAI Team
"""

import os
import sys
from pathlib import Path

def print_header():
    """Print project header."""
    print("\n" + "="*80)
    print("🌾 SMART AGROAI - Quick Start Guide")
    print("="*80 + "\n")

def print_menu():
    """Print main menu."""
    print("What would you like to do?\n")
    print("1. 📖 Read Documentation")
    print("2. ⚙️  Check Configuration")
    print("3. 🚀 Run Streamlit App")
    print("4. 🧪 Test Disease Detection Module")
    print("5. 📊 Test Yield Prediction Module")
    print("6. 💡 Test Recommendations Module")
    print("7. 📚 View Project Structure")
    print("8. ✅ Run Setup Verification")
    print("9. ❌ Exit\n")

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required. Your version:", f"{version.major}.{version.minor}")
        return False
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    return True

def check_dependencies():
    """Check if required packages are installed."""
    packages = ['config', 'pandas', 'numpy']
    missing = []
    
    for package in packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package}")
            missing.append(package)
    
    return len(missing) == 0

def verify_structure():
    """Verify project structure."""
    required_dirs = [
        'inference',
        'training',
        'app',
        'data',
        'models',
        'utils'
    ]
    
    required_files = [
        'config.py',
        'requirements.txt',
        'README.md',
        'SETUP.md'
    ]
    
    print("\nChecking directories:")
    for dir_name in required_dirs:
        path = Path(dir_name)
        if path.exists():
            print(f"  ✓ {dir_name}/")
        else:
            print(f"  ✗ {dir_name}/ NOT FOUND")
    
    print("\nChecking files:")
    for file_name in required_files:
        path = Path(file_name)
        if path.exists():
            print(f"  ✓ {file_name}")
        else:
            print(f"  ✗ {file_name} NOT FOUND")

def print_documentation():
    """Print documentation guide."""
    print("\n" + "="*80)
    print("📖 DOCUMENTATION")
    print("="*80 + "\n")
    
    docs = {
        "README.md": "Complete project documentation",
        "SETUP.md": "Installation and setup guide",
        "PROJECT_SUMMARY.md": "Executive summary and overview",
        "INDEX.md": "Quick reference guide",
        "config.py": "Configuration reference",
    }
    
    for doc, description in docs.items():
        print(f"• {doc:30} - {description}")
    
    print("\nTo view: Open these files in any text editor")
    print("Or use: cat <filename>  (Linux/macOS) or type <filename>  (Windows)")

def print_structure():
    """Print project structure."""
    print("\n" + "="*80)
    print("📁 PROJECT STRUCTURE")
    print("="*80 + "\n")
    
    structure = """
    smart_agroai/
    ├── config.py                          - Configuration file
    ├── requirements.txt                   - Dependencies
    ├── README.md                          - Full documentation
    ├── SETUP.md                           - Setup guide
    │
    ├── inference/                         - CORE MODULES
    │   ├── disease_detection.py          - Module 1: Disease Detection
    │   ├── yield_prediction.py           - Module 2: Yield Prediction
    │   └── recommendation_engine.py      - Module 3: Recommendations
    │
    ├── training/                          - Training scripts
    │   ├── train_disease_detector.py
    │   ├── train_yield_predictor.py
    │   ├── checkpoints/
    │   └── logs/
    │
    ├── app/                               - Web interface
    │   └── streamlit_app.py
    │
    ├── data/                              - Data management
    │   ├── raw_images/
    │   ├── processed_images/
    │   ├── yield_data.csv
    │   └── datasets/
    │
    ├── models/                            - Trained models
    │   ├── disease_detection_model.h5
    │   └── yield_prediction_model.pkl
    │
    └── utils/                             - Utilities
        └── utilities.py
    """
    
    print(structure)

def main_menu_handler():
    """Handle main menu."""
    while True:
        print_header()
        print_menu()
        
        try:
            choice = input("Enter your choice (1-9): ").strip()
            
            if choice == '1':
                print_documentation()
            
            elif choice == '2':
                print("\n" + "="*80)
                print("⚙️  CHECKING CONFIGURATION")
                print("="*80 + "\n")
                
                print("Python version:")
                check_python_version()
                
                print("\nCore packages:")
                check_dependencies()
                
                print("\nRunning config.py test:")
                os.system("python config.py")
            
            elif choice == '3':
                print("\n" + "="*80)
                print("🚀 STARTING STREAMLIT APP")
                print("="*80)
                print("\nThe app will open at: http://localhost:8501")
                print("Press Ctrl+C to stop\n")
                
                os.system("streamlit run app/streamlit_app.py")
            
            elif choice == '4':
                print("\n" + "="*80)
                print("🧪 TESTING DISEASE DETECTION")
                print("="*80 + "\n")
                
                try:
                    from inference.disease_detection import PlantDiseaseDetector
                    
                    print("Initializing detector...")
                    detector = PlantDiseaseDetector()
                    
                    print("Building model architecture...")
                    detector.build_model()
                    
                    print("Compiling model...")
                    detector.compile_model()
                    
                    print("\n✓ Disease Detection module working!")
                    print("  Next: Prepare training data and run train_disease_detector.py")
                
                except Exception as e:
                    print(f"✗ Error: {str(e)}")
                    print("  Check dependencies: pip install -r requirements.txt")
            
            elif choice == '5':
                print("\n" + "="*80)
                print("📊 TESTING YIELD PREDICTION")
                print("="*80 + "\n")
                
                try:
                    from inference.yield_prediction import CropYieldPredictor
                    
                    print("Initializing predictor (XGBoost)...")
                    predictor = CropYieldPredictor(model_type="xgboost")
                    
                    print("✓ Yield Prediction module working!")
                    print("  Next: Prepare data and run train_yield_predictor.py")
                
                except Exception as e:
                    print(f"✗ Error: {str(e)}")
                    print("  Check dependencies: pip install -r requirements.txt")
            
            elif choice == '6':
                print("\n" + "="*80)
                print("💡 TESTING RECOMMENDATIONS")
                print("="*80 + "\n")
                
                try:
                    from inference.recommendation_engine import RecommendationEngine
                    
                    print("Initializing engine...")
                    engine = RecommendationEngine()
                    
                    print("\n✓ Recommendation Engine working!")
                    print("  Example: Use with disease detection and yield prediction outputs")
                
                except Exception as e:
                    print(f"✗ Error: {str(e)}")
                    print("  Check dependencies: pip install -r requirements.txt")
            
            elif choice == '7':
                print_structure()
            
            elif choice == '8':
                print("\n" + "="*80)
                print("✅ SETUP VERIFICATION")
                print("="*80 + "\n")
                
                print("Python version:")
                if not check_python_version():
                    print("  Please install Python 3.8+")
                    continue
                
                print("\nProject structure:")
                verify_structure()
                
                print("\n\n✅ All checks complete!")
            
            elif choice == '9':
                print("\nGoodbye! 🌾\n")
                break
            
            else:
                print("❌ Invalid choice. Please enter 1-9.")
                input("Press Enter to continue...")
        
        except KeyboardInterrupt:
            print("\n\nGoodbye! 🌾\n")
            break
        except Exception as e:
            print(f"Error: {str(e)}")
            input("Press Enter to continue...")

if __name__ == "__main__":
    try:
        main_menu_handler()
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        sys.exit(1)
