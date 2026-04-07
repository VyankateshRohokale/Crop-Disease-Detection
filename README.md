# 🌱 Federated Learning Crop Disease Detection

**Lightweight CNN + Federated Learning + Explainable AI**

## 🎯 Project Overview

This system implements federated learning for crop disease detection using:
- **CNN**: MobileNetV2 (lightweight for mobile devices)
- **Federated Learning**: Flower framework with FedAvg
- **Explainable AI**: Grad-CAM for disease localization

## 🏗️ Architecture

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Client 1  │    │   Client 2  │    │   Client N  │
│  (Farm A)   │    │  (Farm B)   │    │  (Farm C)   │
└──────┬──────┘    └──────┬──────┘    └──────┬──────┘
       │                  │                  │
       └──────────────────┼──────────────────┘
                          │
                   ┌──────▼──────┐
                   │ FL Server   │
                   │ (FedAvg)    │
                   └─────────────┘
```

## 🚀 Quick Start

### 1. Setup
```bash
./setup.sh
```

### 2. Run Complete Demo
```bash
python main.py
```

### 3. Run Federated Learning (3 terminals)
```bash
# Terminal 1 - Server
python federated/server.py

# Terminal 2 - Client 1
python -c "from main import run_client_demo; run_client_demo(0)"

# Terminal 3 - Client 2  
python -c "from main import run_client_demo; run_client_demo(1)"
```

## 📁 Project Structure

```
crop_project/
├── models/
│   └── cnn_model.py          # MobileNetV2 CNN
├── federated/
│   ├── server.py             # FL Server (FedAvg)
│   └── client.py             # FL Client
├── explainable/
│   └── gradcam.py            # Grad-CAM implementation
├── data/
│   ├── preprocessing.py      # Data utilities
│   └── sample_generator.py   # Sample data creation
├── main.py                   # Complete system demo
└── requirements.txt          # Dependencies
```

## 🧠 Key Features

### ✅ Lightweight CNN
- MobileNetV2 backbone (mobile-optimized)
- 4 disease classes: healthy, bacterial_spot, early_blight, late_blight
- Transfer learning from ImageNet

### ✅ Federated Learning
- **Privacy**: Only model weights shared, not raw data
- **Non-IID**: Handles different data distributions per farm
- **FedAvg**: Standard aggregation algorithm
- **Scalable**: Easy to add more clients

### ✅ Explainable AI
- **Grad-CAM**: Shows infected regions on leaves
- **Visual**: Heatmap overlay on original image
- **Interpretable**: Helps farmers understand predictions

## 📊 System Flow

1. **Local Training**: Each farm trains CNN on local data
2. **Weight Sharing**: Only model weights sent to server
3. **Aggregation**: Server combines weights using FedAvg
4. **Global Model**: Updated model sent back to farms
5. **Prediction**: Classify new leaf images
6. **Explanation**: Grad-CAM shows infected areas

## 🔧 Technical Details

### Dependencies
- TensorFlow 2.13.0
- Flower 1.5.0 (Federated Learning)
- OpenCV 4.8.0
- NumPy, Matplotlib, Pillow

### Model Architecture
```python
MobileNetV2 (pretrained)
    ↓
GlobalAveragePooling2D
    ↓
Dropout(0.2)
    ↓
Dense(128, relu)
    ↓
Dense(4, softmax)  # 4 disease classes
```

### Federated Learning Config
- **Rounds**: 5 federated rounds
- **Clients**: 2-3 simulated farms
- **Strategy**: FedAvg
- **Local Epochs**: 1-2 per round

## 🎓 For Academic Presentation

### Key Points to Mention:
1. **Privacy-Preserving**: Raw farm data never leaves local devices
2. **Collaborative**: Multiple farms improve model together
3. **Explainable**: Farmers can see WHY model made prediction
4. **Lightweight**: Works on mobile/edge devices
5. **Scalable**: Easy to add new farms to federation

### Demo Flow:
1. Show local CNN training
2. Demonstrate federated aggregation
3. Display Grad-CAM explanations
4. Explain privacy benefits

## 🔍 Results

The system demonstrates:
- ✅ Successful federated training across multiple clients
- ✅ Model accuracy improvement through collaboration
- ✅ Clear visual explanations via Grad-CAM
- ✅ Privacy preservation (no raw data sharing)

## 📈 Future Enhancements

- Real PlantVillage dataset integration
- More disease classes
- Mobile app deployment
- Advanced FL strategies (FedProx, FedNova)
- Differential privacy

---

**Built for Academic Project** | **Federated Learning + Computer Vision + Explainable AI**