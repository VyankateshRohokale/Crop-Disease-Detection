#!/usr/bin/env python3
"""
🌱 Crop Disease Detection - Flask Web App
Accepts real leaf image input and returns:
- Disease prediction
- Confidence score
- Grad-CAM heatmap
"""

import os
import sys
import base64
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from PIL import Image
import io

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.cnn_model import create_model
from explainable.gradcam import GradCAM

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

CLASSES = ['healthy', 'bacterial_spot', 'early_blight', 'late_blight']
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model once at startup
print("🔄 Loading model...")
model = create_model()

def train_on_real_data():
    """Train model on real PlantVillage images"""
    print("🏋️  Training on real leaf images...")
    data, labels = [], []
    data_dir = "data/train"

    for class_idx, class_name in enumerate(CLASSES):
        class_dir = f"{data_dir}/{class_name}"
        files = [f for f in os.listdir(class_dir) if not f.startswith('.')]
        for img_file in files:
            try:
                img_path = f"{class_dir}/{img_file}"
                img = Image.open(img_path).convert('RGB').resize((224, 224))
                data.append(tf.keras.utils.img_to_array(img) / 255.0)
                labels.append(class_idx)
            except Exception:
                pass

    data = np.array(data)
    labels_cat = tf.keras.utils.to_categorical(labels, 4)
    print(f"📊 Training on {len(data)} real images...")

    model.fit(
        data, labels_cat,
        epochs=5,
        batch_size=16,
        validation_split=0.2,
        verbose=1
    )
    print("✅ Model trained on real data!")

train_on_real_data()
gradcam = GradCAM(model)
print("✅ System ready!")

def image_to_base64(img_array):
    """Convert numpy image array to base64 string for HTML display"""
    img = Image.fromarray(img_array.astype(np.uint8))
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{img_base64}"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Accept leaf image and return prediction + Grad-CAM"""
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Check file type
    allowed = {'jpg', 'jpeg', 'png', 'webp'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': f'File type .{ext} not supported. Use JPG, PNG or WEBP'}), 400
    
    try:
        # Read and preprocess image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img_resized = img.resize((224, 224))
        
        # Prepare for model
        img_array = tf.keras.utils.img_to_array(img_resized) / 255.0
        img_input = np.expand_dims(img_array, axis=0)
        
        # Get prediction
        preds = model.predict(img_input, verbose=0)
        pred_class = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]))
        probabilities = preds[0].tolist()
        
        # Confidence status
        if confidence >= 0.6:
            status = "High Confidence"
        elif confidence >= 0.4:
            status = "Medium Confidence"
        else:
            status = "Low Confidence - Uncertain"
        
        # Generate Grad-CAM heatmap
        original_img_np = np.array(img_resized)
        
        try:
            heatmap = gradcam.make_gradcam_heatmap(img_input, pred_class)
            cam_img = gradcam.visualize_gradcam(original_img_np, heatmap)
            gradcam_b64 = image_to_base64(cam_img)
        except Exception as e:
            print(f"Grad-CAM error: {e}")
            gradcam_b64 = image_to_base64(original_img_np)
        
        # Convert original image to base64
        original_b64 = image_to_base64(original_img_np)
        
        return jsonify({
            'disease': CLASSES[pred_class],
            'confidence': confidence,
            'class_index': pred_class,
            'probabilities': probabilities,
            'status': status,
            'original_image': original_b64,
            'gradcam_image': gradcam_b64
        })
    
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

if __name__ == '__main__':
    print("\n🌱 Crop Disease Detection Web App")
    print("=" * 40)
    print("🚀 Open your browser at: http://localhost:5001")
    print("📷 Upload any leaf image to detect disease")
    print("=" * 40)
    app.run(debug=False, host='0.0.0.0', port=5001)