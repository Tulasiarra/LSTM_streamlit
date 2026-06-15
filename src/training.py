import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

def run_training_pipeline():
    print("=" * 60)
    print("[SYSTEM] Initializing TensorFlow LSTM NLP Training Pipeline...")
    print("=" * 60)
    os.makedirs("models", exist_ok=True)
    
    # 1. Vocabulary Mapping Dictionary
    vocab = {"<PAD>": 0, "excellent": 1, "robust": 2, "efficient": 3, "flawless": 4, 
             "broken": 5, "defective": 6, "unstable": 7, "poor": 8, "laggy": 9}
    
    # 2. Text data padded to fixed length of 5 tokens
    X_train = np.array([
        [1, 2, 3, 0, 0],  # Positive
        [4, 1, 2, 0, 0],  # Positive
        [5, 6, 7, 0, 0],  # Negative
        [8, 9, 6, 0, 0]   # Negative
    ], dtype=np.int32)
    
    y_train = np.array([[1.0], [1.0], [0.0], [0.0]], dtype=np.float32)
    
    # 3. Keras LSTM Architecture
    model = Sequential([
        Embedding(input_dim=len(vocab), output_dim=16, mask_zero=True, input_length=5),
        LSTM(32, return_sequences=False),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    print("\n[INFO] Commencing Keras model training...")
    model.fit(X_train, y_train, epochs=25, batch_size=2, verbose=1)
    
    # 4. Save Native Keras model format
    model.save("models/lstm_sentiment_model.h5")
    with open("models/vocabulary.pkl", "wb") as f:
        pickle.dump(vocab, f)
    print("\n✅ [SUCCESS] LSTM parameters and token index weights saved safely.")

if __name__ == "__main__":
    run_training_pipeline()