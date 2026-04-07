import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import ssl

# Fix SSL certificate issues
ssl._create_default_https_context = ssl._create_unverified_context

def create_model(num_classes=4, input_shape=(224, 224, 3)):
    """Create improved CNN model using MobileNetV2 with ImageNet weights"""
    try:
        # Use pretrained MobileNetV2
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Add custom head
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.3)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.2)(x)
        predictions = Dense(num_classes, activation='softmax')(x)
        
        model = Model(inputs=base_model.input, outputs=predictions)
        
    except Exception as e:
        print(f"⚠️  Using fallback model (ImageNet download failed): {e}")
        # Fallback to custom CNN
        from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten
        from tensorflow.keras.models import Sequential
        
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Conv2D(256, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            GlobalAveragePooling2D(),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.2),
            Dense(num_classes, activation='softmax')
        ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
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