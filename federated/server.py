import flwr as fl
from flwr.server.strategy import FedAvg
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn_model import create_model, get_model_weights
import tensorflow as tf

def get_evaluate_fn():
    """Return evaluation function for server"""
    model = create_model()
    
    def evaluate(server_round, parameters, config):
        """Evaluate global model"""
        model.set_weights(parameters)
        # In real scenario, use validation dataset
        # For demo, return dummy metrics
        return 0.5, {"accuracy": 0.85}
    
    return evaluate

def start_server(num_rounds=5, min_clients=2, server_address="localhost:8081"):
    """Start federated learning server"""
    
    # Initialize global model
    model = create_model()
    initial_parameters = get_model_weights(model)
    
    # Define strategy (FedAvg)
    strategy = FedAvg(
        fraction_fit=1.0,  # Use all available clients
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        initial_parameters=fl.common.ndarrays_to_parameters(initial_parameters),
        evaluate_fn=get_evaluate_fn(),
    )
    
    # Configure server
    config = fl.server.ServerConfig(num_rounds=num_rounds)
    
    print(f"Starting federated learning server for {num_rounds} rounds...")
    print(f"Server address: {server_address}")
    print(f"Waiting for {min_clients} clients to connect...")
    print("Note: Ignore deprecation warnings - using compatible version")
    
    # Start server
    try:
        fl.server.start_server(
            server_address=server_address,
            config=config,
            strategy=strategy,
        )
    except Exception as e:
        if "already in use" in str(e):
            print(f"Port busy, trying alternative port...")
            alt_address = "localhost:8082"
            print(f"Retrying with: {alt_address}")
            fl.server.start_server(
                server_address=alt_address,
                config=config,
                strategy=strategy,
            )
        else:
            raise e

if __name__ == "__main__":
    start_server()