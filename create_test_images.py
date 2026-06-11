"""
Generate sample test images for disease detection demo.
Run this to create placeholder images for testing.
"""

import os
import numpy as np
from PIL import Image, ImageDraw
import json

def create_sample_images():
    """Create sample leaf images for testing."""
    
    # Create test samples directory
    test_dir = 'data/processed_images/test_samples'
    os.makedirs(test_dir, exist_ok=True)
    
    # Load disease labels
    with open('data/disease_config.json', 'r') as f:
        labels_data = json.load(f)
    
    # Create a sample image for each crop type with a healthy leaf
    samples = {
        'tomato_healthy.jpg': 'Tomato - Healthy',
        'tomato_diseased.jpg': 'Tomato - Early Blight',
        'potato_healthy.jpg': 'Potato - Healthy',
        'potato_diseased.jpg': 'Potato - Late Blight',
        'corn_healthy.jpg': 'Corn - Healthy',
        'corn_diseased.jpg': 'Corn - Northern Leaf Blight',
        'apple_healthy.jpg': 'Apple - Healthy',
        'apple_diseased.jpg': 'Apple - Apple Scab',
        'grape_healthy.jpg': 'Grape - Healthy',
        'grape_diseased.jpg': 'Grape - Black Rot',
        'pepper_healthy.jpg': 'Pepper - Healthy',
        'pepper_diseased.jpg': 'Pepper - Bacterial Spot',
        'strawberry_healthy.jpg': 'Strawberry - Healthy',
        'squash_healthy.jpg': 'Squash - Healthy',
    }
    
    for filename, label in samples.items():
        # Create image (224x224 as per model requirements)
        width, height = 224, 224
        
        # Create RGB image
        is_diseased = 'diseased' in filename.lower()
        
        if is_diseased:
            # Brown/reddish tones for diseased
            img = Image.new('RGB', (width, height), color=(100, 80, 60))
        else:
            # Green tones for healthy
            img = Image.new('RGB', (width, height), color=(50, 120, 50))
        
        # Add some texture
        draw = ImageDraw.Draw(img, 'RGBA')
        
        # Draw some leaf-like patterns
        for i in range(0, width, 20):
            color = (np.random.randint(30, 150), np.random.randint(80, 180), np.random.randint(30, 100), 128)
            draw.line([(i, 0), (i + 50, height)], fill=color, width=2)
        
        # Add some spots for diseased leaves
        if is_diseased:
            for _ in range(10):
                x = np.random.randint(0, width)
                y = np.random.randint(0, height)
                r = np.random.randint(3, 15)
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(139, 69, 19, 200))
        
        # Save image
        img_path = os.path.join(test_dir, filename)
        img.save(img_path, 'JPEG', quality=85)
        print(f"✅ Created: {img_path} - {label}")
    
    print(f"\n🎉 Sample images created in {test_dir}/")
    print(f"   Total: {len(samples)} test images")
    print("   Use these images to test the disease detection feature!")

if __name__ == '__main__':
    create_sample_images()
