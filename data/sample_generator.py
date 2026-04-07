import numpy as np
import os
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import random

def generate_realistic_leaf(size=(224, 224), disease_type='healthy'):
    """Generate more realistic leaf with disease patterns"""
    # Create base leaf shape
    img = Image.new('RGB', size, color=(245, 245, 220))  # Beige background
    draw = ImageDraw.Draw(img)
    
    # Draw realistic leaf shape
    leaf_color = (34, 139, 34) if disease_type == 'healthy' else (50, 120, 50)
    
    # Main leaf body
    draw.ellipse([30, 40, size[0]-30, size[1]-40], fill=leaf_color)
    
    # Add leaf veins
    vein_color = (20, 100, 20)
    # Central vein
    draw.line([size[0]//2, 40, size[0]//2, size[1]-40], fill=vein_color, width=3)
    # Side veins
    for i in range(5):
        y_pos = 60 + i * 25
        draw.line([size[0]//2, y_pos, 50 + i*10, y_pos-10], fill=vein_color, width=1)
        draw.line([size[0]//2, y_pos, size[0]-50-i*10, y_pos-10], fill=vein_color, width=1)
    
    # Add disease patterns based on type
    if disease_type == 'bacterial_spot':
        # Dark circular spots
        for _ in range(random.randint(5, 12)):
            x = random.randint(50, size[0]-50)
            y = random.randint(60, size[1]-60)
            radius = random.randint(3, 8)
            spot_color = (139, 69, 19)  # Brown
            draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=spot_color)
            # Add darker center
            draw.ellipse([x-radius//2, y-radius//2, x+radius//2, y+radius//2], fill=(101, 67, 33))
            
    elif disease_type == 'early_blight':
        # Concentric ring patterns
        for _ in range(random.randint(3, 7)):
            x = random.randint(60, size[0]-60)
            y = random.randint(70, size[1]-70)
            for ring in range(3):
                radius = 8 + ring * 4
                ring_color = (160-ring*20, 82-ring*10, 45-ring*5)
                draw.ellipse([x-radius, y-radius, x+radius, y+radius], outline=ring_color, width=2)
                
    elif disease_type == 'late_blight':
        # Large irregular blotches
        for _ in range(random.randint(2, 5)):
            x = random.randint(70, size[0]-70)
            y = random.randint(80, size[1]-80)
            # Create irregular shape
            points = []
            for angle in range(0, 360, 45):
                radius = random.randint(15, 25)
                px = x + radius * np.cos(np.radians(angle))
                py = y + radius * np.sin(np.radians(angle))
                points.append((px, py))
            draw.polygon(points, fill=(105, 105, 105))  # Dark gray
            # Add darker edges
            draw.polygon(points, outline=(70, 70, 70), width=2)
    
    # Add realistic texture and noise
    img_array = np.array(img)
    
    # Add subtle noise
    noise = np.random.normal(0, 8, img_array.shape)
    img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    
    # Convert back to PIL for filters
    img = Image.fromarray(img_array)
    
    # Add slight blur for realism
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    
    # Adjust brightness and contrast randomly
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.8, 1.2))
    
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(random.uniform(0.9, 1.1))
    
    return img

def generate_sample_data(data_dir="data/sample_images", num_samples=200):
    """Generate realistic crop disease images for testing"""
    
    classes = ['healthy', 'bacterial_spot', 'early_blight', 'late_blight']
    
    # Create directories
    for class_name in classes:
        os.makedirs(f"{data_dir}/{class_name}", exist_ok=True)
    
    samples_per_class = num_samples // 4
    
    for class_idx, class_name in enumerate(classes):
        print(f"Generating {samples_per_class} {class_name} samples...")
        
        for i in range(samples_per_class):
            # Generate realistic leaf
            img = generate_realistic_leaf(disease_type=class_name)
            
            # Save image
            img.save(f"{data_dir}/{class_name}/sample_{i:03d}.jpg", quality=95)
    
    print(f"Generated {num_samples} realistic crop disease images in {data_dir}")

if __name__ == "__main__":
    generate_sample_data(num_samples=200)