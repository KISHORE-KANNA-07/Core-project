# svm_trainer_fast.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC  # <-- CHANGE 1: Import the faster version
from sklearn.metrics import accuracy_score, classification_report
import warnings

# Suppress convergence warnings from LinearSVC for a cleaner output
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')


def train_fast_svm(csv_path):
    """
    Loads data, preprocesses it, and trains a FAST Support Vector Machine classifier.
    """
    df = pd.read_csv(csv_path)
    print("Dataset loaded successfully.")
    
    df_features = df.drop(['src_ip', 'src_port', 'dst_ip', 'dst_port', 'label'], axis=1)
    target = df['label']

    # --- Preprocessing ---
    encoders = {}
    for column in ['protocol', 'fsm_state_sequence']:
        encoder = LabelEncoder()
        df_features[column] = encoder.fit_transform(df_features[column])
        encoders[column] = encoder
    
    scaler = StandardScaler()
    numerical_cols = df_features.select_dtypes(include=['float64', 'int64']).columns
    df_features[numerical_cols] = scaler.fit_transform(df_features[numerical_cols])
    print("Encoded categorical features and scaled numerical features.")

    X_train, X_test, y_train, y_test = train_test_split(
        df_features, target, test_size=0.3, random_state=42, stratify=target
    )

    # --- Train the Fast SVM Model ---
    print("\nTraining the (Fast) LinearSVC model...")
    # <-- CHANGE 2: Use LinearSVC. We add max_iter to ensure it converges.
    model = LinearSVC(random_state=42, C=1.0, max_iter=5000) 
    model.fit(X_train, y_train)
    print("Model training complete.")

    # --- Evaluate the Model ---
    print("\n--- LinearSVC Model Evaluation ---")
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

if __name__ == '__main__':
    feature_file = 'master_dataset.csv'
    train_fast_svm(feature_file)