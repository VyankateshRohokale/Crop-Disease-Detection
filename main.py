#!/usr/bin/env python3
"""
Federated Learning Crop Disease Detection System
Integrates: CNN + Federated Learning + Grad-CAM
"""

import os
import sys
import subprocess
import time
import threading
import numpy as np
import tensorflow as tf
from multiprocessing import Process

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.cnn_model import create_model
from data.preprocessing import simulate_client_data, CLASSES
from data.sample_generator import generate_sample_data
from explainable.gradcam import GradCAM
from federated.server import start_server
from federated.client import start_client

def setup_data():
    """Setup sample data for testing"""
    print("🌱 Setting up sample crop disease data...")
    generate_sample_data(num_samples=120)
    
    # Create simple dataset for FL simulation
    data_dir = "data/sample_images"
    all_data = []
    all_labels = []
    
    for class_idx, class_name in enumerate(CLASSES):
        class_dir = f"{data_dir}/{class_name}"
        for img_file in os.listdir(class_dir):
            if img_file.endswith('.jpg'):
                # Load image as array (simplified)
                img_path = f"{class_dir}/{img_file}"
                # For demo, create random data
                img_data = np.random.rand(224, 224, 3)
                all_data.append(img_data)
                all_labels.append(class_idx)
    
    return np.array(all_data), np.array(all_labels)

def run_server():
    """Run federated learning server"""
    print("🖥️  Starting FL Server...")
    start_server(num_rounds=3, min_clients=2)

def run_client(client_data, client_labels, client_id):
    """Run federated learning client"""
    print(f"📱 Starting FL Client {client_id}...")
    time.sleep(2)  # Wait for server
    start_client(client_data, client_labels, client_id)

def demonstrate_gradcam():
    """Demonstrate Grad-CAM explainability"""
    print("🔍 Demonstrating Grad-CAM...")
    
    # Create and train a simple model for demo
    model = create_model()
    
    # Generate dummy training data
    x_dummy = np.random.rand(50, 224, 224, 3)
    y_dummy = np.random.randint(0, 4, (50,))
    y_dummy = tf.keras.utils.to_categorical(y_dummy, 4)
    
    # Quick training for demo
    model.fit(x_dummy, y_dummy, epochs=1, verbose=0)
    
    # Create Grad-CAM instance
    gradcam = GradCAM(model)
    
    # Generate sample image for explanation
    sample_img = np.random.rand(224, 224, 3) * 255
    sample_img = sample_img.astype(np.uint8)
    
    # Save sample image
    from PIL import Image
    Image.fromarray(sample_img).save("sample_leaf.jpg")
    
    # Generate explanation
    try:
        cam_img, pred_class, confidence = gradcam.explain_prediction(
            "sample_leaf.jpg", 
            "gradcam_result.png"
        )
        print(f"✅ Grad-CAM generated! Prediction: {CLASSES[pred_class]} ({confidence:.2f})")
        print("📊 Check 'gradcam_result.png' for visualization")
    except Exception as e:
        print(f"⚠️  Grad-CAM demo error: {e}")

def main():
    """Main system demonstration"""
    print("🚀 Federated Learning Crop Disease Detection System")
    print("=" * 50)
    
    # Phase 1: Setup
    print("\n📋 Phase 1: Data Setup")
    data, labels = setup_data()
    
    # Phase 2: Simulate FL clients
    print("\n🔗 Phase 2: Federated Learning Simulation")
    client_datasets = simulate_client_data(
        list(zip(data, labels)), 
        num_clients=2
    )
    
    print(f"✅ Created {len(client_datasets)} federated clients")
    for i, (client_data, client_labels) in enumerate(client_datasets):
        print(f"   Client {i}: {len(client_data)} samples")
    
    # Phase 3: Run FL (simplified demo)
    print("\n⚡ Phase 3: Federated Learning Demo")
    print("Note: For full FL demo, run server and clients separately")
    
    # Demonstrate local training
    model = create_model()
    client_data, client_labels = client_datasets[0]
    
    # Convert labels to categorical
    import tensorflow as tf
    y_cat = tf.keras.utils.to_categorical(client_labels, 4)
    
    print("🏋️  Training local model...")
    history = model.fit(
        client_data, y_cat,
        epochs=2,
        batch_size=16,
        verbose=1
    )
    
    print(f"✅ Local training completed. Final accuracy: {history.history['accuracy'][-1]:.3f}")
    
    # Phase 4: Explainable AI
    print("\n🧠 Phase 4: Explainable AI (Grad-CAM)")
    demonstrate_gradcam()
    
    print("\n🎉 System Demo Complete!")
    print("\n📖 To run full federated learning:")
    print("1. Terminal 1: python federated/server.py")
    print("2. Terminal 2: python -c 'from main import run_client_demo; run_client_demo(0)'")
    print("3. Terminal 3: python -c 'from main import run_client_demo; run_client_demo(1)'")

def run_client_demo(client_id):
    """Helper function to run individual client"""
    data, labels = setup_data()
    client_datasets = simulate_client_data(list(zip(data, labels)), num_clients=2)
    client_data, client_labels = client_datasets[client_id]
    run_client(client_data, client_labels, client_id)

if __name__ == "__main__":
    main()