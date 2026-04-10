import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import ssl

# Fix SSL certificate issues
ssl._create_default_https_context = ssl._create_unverified_context

def create_model(input_shape=(224, 224, 3), num_classes=4):
    # Load pretrained MobileNetV2 (without top layer)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False

    # Add custom classification layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    # Final model
    model = Model(inputs=base_model.input, outputs=predictions)

    # Compile
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def get_model_weights(model):
    """Get model weights for federated learning"""
    return model.get_weights()

def set_model_weights(model, weights):
    """Set model weights from federated aggregation"""
    model.set_weights(weights)
