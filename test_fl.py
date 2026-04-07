#!/usr/bin/env python3
"""
Simple Federated Learning Test
"""

import subprocess
import time
import sys
import os
import signal

def cleanup_processes():
    """Kill any existing FL processes"""
    try:
        subprocess.run(["pkill", "-f", "federated"], capture_output=True)
        print("🧹 Cleaned up existing processes")
    except:
        pass

def test_fl_simple():
    """Test FL with simple approach"""
    print("🚀 Testing Federated Learning System")
    print("=" * 40)
    
    # Add project root to path
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    from main import setup_data, run_client_demo
    from data.preprocessing import simulate_client_data
    
    # Setup data
    print("📊 Setting up test data...")
    data, labels = setup_data()
    client_datasets = simulate_client_data(list(zip(data, labels)), num_clients=2)
    
    print(f"✅ Created {len(client_datasets)} clients with data")
    
    # Test individual client training (without server)
    print("\n🏋️ Testing local client training...")
    
    from federated.client import CropDiseaseClient
    import tensorflow as tf
    
    client_data, client_labels = client_datasets[0]
    client = CropDiseaseClient(client_data, client_labels, 0)
    
    # Test local training
    y_cat = tf.keras.utils.to_categorical(client_labels, 4)
    history = client.model.fit(client_data, y_cat, epochs=1, verbose=1)
    
    print(f"✅ Client training successful! Accuracy: {history.history['accuracy'][-1]:.3f}")
    
    print("\n🎉 Federated Learning components working!")
    print("\n📋 To test full FL (3 terminals needed):")
    print("1. Terminal 1: python3 federated/server.py")
    print("2. Terminal 2: python3 -c 'from test_fl import run_client; run_client(0)'")
    print("3. Terminal 3: python3 -c 'from test_fl import run_client; run_client(1)'")

def run_client(client_id):
    """Helper to run individual client"""
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from main import setup_data, run_client_demo
    run_client_demo(client_id)

if __name__ == "__main__":
    cleanup_processes()
    time.sleep(1)
    test_fl_simple()