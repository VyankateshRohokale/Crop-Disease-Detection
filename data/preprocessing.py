import tensorflow as tf
import numpy as np
import os
from sklearn.model_selection import train_test_split

# Disease classes (simplified)
CLASSES = ['healthy', 'bacterial_spot', 'early_blight', 'late_blight']

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess single image"""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_image(image, channels=3)
    image = tf.image.resize(image, target_size)
    image = tf.cast(image, tf.float32) / 255.0
    return image

def create_dataset(data_dir, batch_size=32):
    """Create TensorFlow dataset from directory"""
    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(224, 224),
        batch_size=batch_size,
        class_names=CLASSES
    )
    
    val_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(224, 224),
        batch_size=batch_size,
        class_names=CLASSES
    )
    
    # Normalize
    normalization_layer = tf.keras.utils.Rescaling(1./255)
    dataset = dataset.map(lambda x, y: (normalization_layer(x), y))
    val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))
    
    return dataset, val_dataset

def simulate_client_data(data_labels_list, num_clients=3):
    """Split dataset for federated clients (Non-IID simulation)"""
    # Extract data and labels from list of tuples
    data = np.array([item[0] for item in data_labels_list])
    labels = np.array([item[1] for item in data_labels_list])
    
    # Create non-IID splits (each client gets different class distributions)
    client_datasets = []
    data_per_client = len(data) // num_clients
    
    for i in range(num_clients):
        start_idx = i * data_per_client
        end_idx = (i + 1) * data_per_client if i < num_clients - 1 else len(data)
        
        client_data = data[start_idx:end_idx]
        client_labels = labels[start_idx:end_idx]
        
        client_datasets.append((client_data, client_labels))
    
    return client_datasets