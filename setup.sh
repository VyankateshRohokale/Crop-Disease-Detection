#!/bin/bash

echo "🚀 Setting up Federated Learning Crop Disease Detection"
echo "=================================================="

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "✅ Setup complete!"
echo ""
echo "🎯 Quick Start Options:"
echo ""
echo "1️⃣  Full Demo (recommended):"
echo "   python main.py"
echo ""
echo "2️⃣  Federated Learning (3 terminals needed):"
echo "   Terminal 1: python federated/server.py"
echo "   Terminal 2: python -c 'from main import run_client_demo; run_client_demo(0)'"
echo "   Terminal 3: python -c 'from main import run_client_demo; run_client_demo(1)'"
echo ""
echo "3️⃣  Generate sample data only:"
echo "   python data/sample_generator.py"
echo ""
echo "📊 Your project structure:"
echo "├── models/        # CNN (MobileNet)"
echo "├── federated/     # FL Client/Server"
echo "├── explainable/   # Grad-CAM"
echo "├── data/          # Dataset & preprocessing"
echo "└── main.py        # Complete demo"