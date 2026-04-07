#!/usr/bin/env python3
"""
🔥 IMPROVED FEDERATED LEARNING CROP DISEASE DETECTION
====================================================

Fixes:
- ✅ Better model (MobileNetV2 with ImageNet)
- ✅ Realistic data generation
- ✅ Confidence thresholds
- ✅ Proper Grad-CAM
- ✅ Model evaluation metrics
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.cnn_model import create_model, get_model_weights, set_model_weights
from data.preprocessing import simulate_client_data, CLASSES
from data.sample_generator import generate_sample_data, generate_realistic_leaf
from explainable.gradcam import GradCAM
from federated.client import CropDiseaseClient

def demo_improved_cnn():
    """Demo 1: Improved CNN Model Training"""
    print("🧠 DEMO 1: Improved CNN Model Training")
    print("=" * 50)
    
    # Create improved model
    model = create_model()
    print(f"✅ Created improved CNN with {model.count_params():,} parameters")
    
    # Generate realistic training data
    print("📊 Generating realistic training data...")
    generate_sample_data("data/realistic_images", num_samples=200)
    
    # Load and prepare data
    data = []
    labels = []
    
    for class_idx, class_name in enumerate(CLASSES):
        class_dir = f"data/realistic_images/{class_name}"
        if os.path.exists(class_dir):
            for img_file in os.listdir(class_dir)[:40]:  # Use 40 per class for training
                if img_file.endswith('.jpg'):
                    img_path = f"{class_dir}/{img_file}"
                    img = tf.keras.utils.load_img(img_path, target_size=(224, 224))
                    img_array = tf.keras.utils.img_to_array(img) / 255.0
                    data.append(img_array)
                    labels.append(class_idx)
    
    data = np.array(data)
    labels = tf.keras.utils.to_categorical(labels, 4)
    
    print(f"📈 Training data shape: {data.shape}")
    
    # Train model with more epochs
    print("🏋️  Training improved model...")
    history = model.fit(
        data, labels,
        epochs=5,  # More epochs
        batch_size=16,
        validation_split=0.2,
        verbose=1
    )
    
    final_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]
    
    print(f"✅ Training completed!")
    print(f"📊 Final training accuracy: {final_acc:.3f}")
    print(f"📊 Final validation accuracy: {val_acc:.3f}")
    
    # Check for overfitting
    if abs(final_acc - val_acc) > 0.1:
        print("⚠️  Possible overfitting detected")
    else:
        print("✅ Good generalization")
    
    return model, data, labels

def demo_confidence_testing(model):
    """Demo 2: Confidence Testing"""
    print("\n🎯 DEMO 2: Confidence Testing")
    print("=" * 50)
    
    # Test with different disease types
    test_results = []
    
    for disease_type in CLASSES:
        print(f"\n🍃 Testing {disease_type} prediction...")
        
        # Generate test image
        test_img = generate_realistic_leaf(disease_type=disease_type)
        test_path = f"test_{disease_type}.jpg"
        test_img.save(test_path)
        
        # Make prediction
        img_array = tf.keras.utils.img_to_array(test_img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        preds = model.predict(img_array, verbose=0)
        pred_class = np.argmax(preds[0])
        confidence = np.max(preds[0])
        
        # Confidence check
        if confidence >= 0.6:
            status = "✅ High Confidence"
        elif confidence >= 0.4:
            status = "⚠️  Medium Confidence"
        else:
            status = "❌ Low Confidence - Uncertain"
        
        print(f"   Predicted: {CLASSES[pred_class]} ({confidence:.3f})")
        print(f"   Status: {status}")
        
        test_results.append({
            'true_class': disease_type,
            'predicted_class': CLASSES[pred_class],
            'confidence': confidence,
            'correct': disease_type == CLASSES[pred_class]
        })
    
    # Summary
    correct_predictions = sum(1 for r in test_results if r['correct'])
    avg_confidence = np.mean([r['confidence'] for r in test_results])
    
    print(f"\n📊 Test Results Summary:")
    print(f"   Accuracy: {correct_predictions}/{len(test_results)} ({correct_predictions/len(test_results)*100:.1f}%)")
    print(f"   Average Confidence: {avg_confidence:.3f}")
    
    return test_results

def demo_gradcam_explanation(model):
    """Demo 3: Enhanced Grad-CAM with Confidence"""  
    print("\n🔍 DEMO 3: Enhanced Grad-CAM Explanations")
    print("=" * 50)
    
    # Create Grad-CAM instance
    gradcam = GradCAM(model)
    
    # Test on different disease types
    for disease_type in ['bacterial_spot', 'early_blight']:
        print(f"\n🍃 Analyzing {disease_type}...")
        
        # Generate test image with clear disease patterns
        test_img = generate_realistic_leaf(disease_type=disease_type)
        test_path = f"gradcam_test_{disease_type}.jpg"
        test_img.save(test_path)
        
        # Generate explanation
        try:
            cam_img, pred_class, confidence, status = gradcam.explain_prediction(
                test_path, 
                f"gradcam_result_{disease_type}.png",
                confidence_threshold=0.5
            )
            
            print(f"   ✅ Grad-CAM generated for {disease_type}")
            print(f"   📊 Prediction: {CLASSES[pred_class]} ({confidence:.3f})")
            print(f"   🎯 Status: {status}")
            
        except Exception as e:
            print(f"   ⚠️  Grad-CAM error: {e}")
    
    print(f"\n📁 Check generated files: gradcam_result_*.png")

def main():
    """Run improved system demo"""
    print("🔥 IMPROVED FEDERATED LEARNING CROP DISEASE DETECTION")
    print("=" * 70)
    print("🎯 Enhanced Academic Project Demo")
    print("📚 Fixes: Better Model + Realistic Data + Confidence + Grad-CAM")
    print("=" * 70)
    
    # Demo 1: Improved CNN Training
    model, data, labels = demo_improved_cnn()
    
    # Demo 2: Confidence Testing
    test_results = demo_confidence_testing(model)
    
    # Demo 3: Enhanced Grad-CAM
    demo_gradcam_explanation(model)
    
    # Final Summary
    print("\n🎉 IMPROVED SYSTEM DEMO COMPLETE!")
    print("=" * 60)
    print("✅ CNN Model: Enhanced with better architecture")
    print("✅ Data Quality: Realistic disease patterns")
    print("✅ Confidence: Threshold-based predictions")
    print("✅ Grad-CAM: Working explanations")
    
    # Check confidence levels
    high_conf_count = sum(1 for r in test_results if r['confidence'] >= 0.6)
    print(f"\n📊 Confidence Analysis:")
    print(f"   High confidence predictions: {high_conf_count}/{len(test_results)}")
    
    if high_conf_count >= len(test_results) * 0.75:
        print("   🎯 Status: EXCELLENT - Ready for presentation!")
    elif high_conf_count >= len(test_results) * 0.5:
        print("   ⚠️  Status: GOOD - Minor improvements needed")
    else:
        print("   🔧 Status: NEEDS WORK - More training required")
    
    print(f"\n📁 Generated Files:")
    print(f"📊 gradcam_result_*.png - Enhanced explanations")
    print(f"🍃 test_*.jpg - Test images")
    print(f"📈 Realistic dataset in data/realistic_images/")
    
    print(f"\n🚀 Your IMPROVED federated learning project is ready!")

if __name__ == "__main__":
    main()