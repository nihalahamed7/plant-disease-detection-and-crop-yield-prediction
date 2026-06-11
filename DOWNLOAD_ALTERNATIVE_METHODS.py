"""
Alternative PlantVillage Dataset Download Method
Uses direct image URL approach for more reliable downloads
"""

import os
import json
import subprocess
from pathlib import Path

print("=" * 70)
print("PLANTVILLAGE DATASET - ALTERNATIVE DOWNLOAD METHOD")
print("=" * 70)

print("\n[*] Method 1: Using Git Clone (RECOMMENDED - More Reliable)")
print("  Run this command in a separate terminal:")
print("\n  git clone https://github.com/spMohanty/PlantVillage-Dataset.git data/plantvillage_raw")
print("\n  Then copy images to organized structure:")
print("  python organize_plantvillage_images.py\n")

print("[*] Method 2: Manual Download")
print("  1. Go to: https://github.com/spMohanty/PlantVillage-Dataset")
print("  2. Click 'Code' → 'Download ZIP'")
print("  3. Extract to: data/plantvillage_raw/")
print("  4. Run: python organize_plantvillage_images.py\n")

print("[*] Method 3: Using Download Manager")
print("  Some tools work better for large downloads:")
print("  - aria2c (command-line tool)")
print("  - wget (Linux/Mac)")
print("  - IDM or Free Download Manager (GUI)\n")

print("[*] Method 4: Direct wget/curl (One-liner)")
print("  wget -O data/plantvillage.zip 'https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip'")
print("  OR")
print("  curl -L -o data/plantvillage.zip 'https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip'\n")

print("=" * 70)
print("NEXT STEPS:")
print("=" * 70)
print("\n1. Choose a download method from above")
print("2. After download completes, the dataset will be in 'data/plantvillage_raw/'")
print("3. Run: python organize_plantvillage_images.py")
print("4. Run: python setup_plantvillage_integration.py")
print("5. Test: streamlit run app/streamlit_app.py\n")

print("ALL SETUP FILES ARE READY AND WAITING FOR THE DATASET!")
