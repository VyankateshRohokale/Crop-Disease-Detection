import flwr as fl
import tensorflow as tf
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn_model import create_model, get_model_weights, set_model_weights

class CropDiseaseClient(fl.client.NumPyClient):
    def __init__(self, client_data, client_labels, client_id):
        self.client_id = client_id
        self.model = create_model()
        self.x_train = client_data
        self.y_train = tf.keras.utils.to_categorical(client_labels, 4)
        
    def get_parameters(self, config):
        """Return model parameters"""
        return get_model_weights(self.model)
    
    def fit(self, parameters, config):
        """Train model locally"""
        # Set global model parameters
        set_model_weights(self.model, parameters)
        
        # Local training
        history = self.model.fit(
            self.x_train, self.y_train,
            epochs=config.get("local_epochs", 1),
            batch_size=config.get("batch_size", 32),
            verbose=0
        )
        
        # Return updated weights and training info
        return (
            get_model_weights(self.model),
            len(self.x_train),
            {"loss": float(history.history["loss"][-1])}
        )
    
    def evaluate(self, parameters, config):
        """Evaluate model"""
        set_model_weights(self.model, parameters)
        
        loss, accuracy = self.model.evaluate(
            self.x_train, self.y_train, 
            verbose=0
        )
        
        return loss, len(self.x_train), {"accuracy": accuracy}

def start_client(client_data, client_labels, client_id, server_address="localhost:8081"):
    """Start federated learning client"""
    client = CropDiseaseClient(client_data, client_labels, client_id)
    print(f"Client {client_id} connecting to {server_address}...")
    try:
        fl.client.start_numpy_client(server_address=server_address, client=client)
    except Exception as e:
        if "Connection refused" in str(e) or "failed to connect" in str(e).lower():
            alt_address = "localhost:8082"
            print(f"Retrying connection to {alt_address}...")
            fl.client.start_numpy_client(server_address=alt_address, client=client)
        else:
            raise e