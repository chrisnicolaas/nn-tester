import tensorflow as tf
from tensorflow.keras import layers, models

def build_keras_reference_model():
    """
    Constructs a Keras Sequential model demonstrating various layer types
    useful for Time-Series analysis (like NASA solar data).
    """
    model = models.Sequential()

    # -------------------------------------------------------------
    # Expected Input: (batch_size, sequence_length, features)
    # E.g., (32, 24 hours, 1 variable)
    # Note: Keras uses channels-last by default, unlike PyTorch
    # -------------------------------------------------------------
    
    # --- 1. CONVOLUTIONAL LAYERS (Feature Extraction) ---
    model.add(layers.Conv1D(
        filters=16, 
        kernel_size=3, 
        padding='same', 
        activation='relu',
        input_shape=(24, 1) # (timesteps, features)
    ))

    # --- 2. NORMALIZATION & POOLING ---
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(pool_size=2))

    # --- 3. RECURRENT SEQUENCE LAYERS ---
    # return_sequences=True passes the full sequence to the next recurrent layer
    model.add(layers.LSTM(units=32, return_sequences=True))
    model.add(layers.Dropout(rate=0.3))
    
    # Final recurrent block
    model.add(layers.GRU(units=16, return_sequences=False))

    # --- 4. FLATTEN AND DENSE OUTPUT ---
    # Usually Flatten isn't needed after an RNN if return_sequences=False, 
    # but included here for reference when moving from Conv2D -> Dense
    # model.add(layers.Flatten()) 
    
    model.add(layers.Dense(units=10, activation='relu'))
    model.add(layers.Dense(units=1, activation='linear')) # Single continuous prediction

    return model

def build_keras_functional_reference():
    """
    Demonstrates the Keras Functional API, allowing for complex branching topologies.
    """
    inputs = tf.keras.Input(shape=(24, 1))
    
    # Branch 1: Deep Feature Extraction
    x1 = layers.Conv1D(16, 3, activation='relu')(inputs)
    x1 = layers.MaxPooling1D(2)(x1)
    
    # Branch 2: Direct Sequence Reading
    x2 = layers.LSTM(16)(inputs)
    
    # Flatten Branch 1 to match dims
    x1 = layers.Flatten()(x1)
    
    # Combine Branches
    merged = layers.concatenate([x1, x2])
    
    # Output
    outputs = layers.Dense(1)(merged)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model

if __name__ == "__main__":
    print("--- TENSORFLOW/KERAS SEQUENTIAL SUMMARY ---")
    sequential_model = build_keras_reference_model()
    # Keras provides a beautiful built-in summary table
    sequential_model.summary()
    
    print("\n\n--- TENSORFLOW/KERAS FUNCTIONAL SUMMARY ---")
    functional_model = build_keras_functional_reference()
    functional_model.summary()
    
    print("\nModel initialization successful.")
