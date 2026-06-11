"""
Quick Demo - Show Test Images Available for Testing
"""

import os
from pathlib import Path

def list_test_images():
    """List all test images available."""
    print("\n" + "="*70)
    print("🖼️  SAMPLE TEST IMAGES READY TO USE")
    print("="*70)
    
    test_dir = Path("test_images")
    if not test_dir.exists():
        print("❌ test_images folder not found")
        return
    
    images = sorted(test_dir.glob("*.jpg"))
    
    print(f"\n✅ Found {len(images)} test images\n")
    print("IMAGES TO TEST:\n")
    
    for i, img in enumerate(images, 1):
        disease = img.stem.replace("_sample", "")
        print(f"{i:2}. {disease}")
        print(f"    File: {img.name}")
        print()
    
    print("="*70)
    print("HOW TO TEST:")
    print("="*70)
    print("""
1. Start the app: streamlit run app/streamlit_app.py

2. Go to "Disease Detection" tab

3. Upload any image from test_images/ folder

4. You should now see:
   ✅ Crop Type (e.g., "Tomato", "Apple", "Corn")
   ✅ Disease Name 
   ✅ Severity Level
   ✅ Confidence Score

EXAMPLE TEST IMAGES:
• Apple___Apple_scab_sample.jpg → Apple crop with scab disease
• Tomato___Early_blight_sample.jpg → Tomato crop with early blight
• Potato___Late_blight_sample.jpg → Potato crop with late blight
• Corn___Common_rust_sample.jpg → Corn with rust disease
• Grape___Black_rot_sample.jpg → Grape with black rot

Try uploading these and the crop type will show correctly! 🌾
    """)

if __name__ == "__main__":
    list_test_images()
