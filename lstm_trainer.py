# lstm_trainer.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, concatenate
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report

def train_lstm(csv_path):
    """
    Loads data, preprocesses it for a hybrid model, and trains an LSTM classifier.
    """
    df = pd.read_csv(csv_path)
    print("Dataset loaded successfully.")

    # --- 1. Preprocessing ---
    # a) Encode the target labels ('email', 'aim-chat', etc.)
    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['label'])
    
    # b) Separate statistical and sequence features
    statistical_features = df.select_dtypes(include=np.number).drop(['label_encoded'], axis=1)
    sequence_features = df['fsm_state_sequence']

    # c) Scale statistical features
    scaler = StandardScaler()
    statistical_features_scaled = scaler.fit_transform(statistical_features)
    print("Scaled statistical features.")

    # d) Preprocess sequence features for the LSTM
    # We treat 'NON_TCP' as a valid part of our vocabulary
    sequence_features = sequence_features.fillna('UNKNOWN') 
    tokenizer = Tokenizer(split='->')
    tokenizer.fit_on_texts(sequence_features)
    sequences_tokenized = tokenizer.texts_to_sequences(sequence_features)
    
    # Pad sequences to ensure they all have the same length
    max_sequence_len = max(len(x) for x in sequences_tokenized)
    sequences_padded = pad_sequences(sequences_tokenized, maxlen=max_sequence_len, padding='post')
    vocab_size = len(tokenizer.word_index) + 1
    print("Tokenized and padded FSM sequence features.")

    # --- 2. Split Data ---
    y = df['label_encoded']
    X_train_stat, X_test_stat, X_train_seq, X_test_seq, y_train, y_test = train_test_split(
        statistical_features_scaled, sequences_padded, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\nData split into training ({len(y_train)} rows) and testing ({len(y_test)} rows) sets.")

    # --- 3. Build the Hybrid LSTM Model ---
    # Input layer for statistical data
    input_stat = Input(shape=(X_train_stat.shape[1],), name='statistical_input')
    dense_stat = Dense(32, activation='relu')(input_stat)

    # Input layer for sequence data
    input_seq = Input(shape=(max_sequence_len,), name='sequence_input')
    embedding_seq = Embedding(input_dim=vocab_size, output_dim=32)(input_seq)
    lstm_seq = LSTM(32)(embedding_seq)

    # Combine both branches
    combined = concatenate([dense_stat, lstm_seq])
    combined_dense = Dense(64, activation='relu')(combined)
    output = Dense(len(label_encoder.classes_), activation='softmax')(combined_dense)

    model = Model(inputs=[input_stat, input_seq], outputs=output)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    print("\nModel Architecture Summary:")
    model.summary()

    # --- 4. Train the Model ---
    print("\nTraining the LSTM model...")
    # epochs=10 means the model will see the entire training data 10 times.
    # batch_size=32 means it will update its weights after seeing 32 samples.
    model.fit(
        [X_train_stat, X_train_seq], y_train,
        validation_data=([X_test_stat, X_test_seq], y_test),
        epochs=10,
        batch_size=32,
        verbose=1
    )
    print("Model training complete.")

    # --- 5. Evaluate the Model ---
    print("\n--- LSTM Model Evaluation ---")
    predictions_proba = model.predict([X_test_stat, X_test_seq])
    predictions = np.argmax(predictions_proba, axis=1)
    
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=label_encoder.classes_, zero_division=0))

if __name__ == '__main__':
    feature_file = 'master_dataset.csv'
    train_lstm(feature_file)