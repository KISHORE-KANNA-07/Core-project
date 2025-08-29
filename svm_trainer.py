# svm_trainer.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

def train_svm(csv_path):
    """
    Loads data, preprocesses it, and trains a Support Vector Machine classifier.
    """
    df = pd.read_csv(csv_path)
    print("Dataset loaded successfully.")
    
    df_features = df.drop(['src_ip', 'src_port', 'dst_ip', 'dst_port', 'label'], axis=1)
    target = df['label']

    # --- Preprocessing ---
    # 1. Encode categorical features (same as before)
    encoders = {}
    for column in ['protocol', 'fsm_state_sequence']:
        encoder = LabelEncoder()
        df_features[column] = encoder.fit_transform(df_features[column])
        encoders[column] = encoder
    
    # 2. NEW: Scale numerical features
    # SVMs are sensitive to the scale of features. We scale them to have a mean of 0 and std dev of 1.
    scaler = StandardScaler()
    numerical_cols = df_features.select_dtypes(include=['float64', 'int64']).columns
    df_features[numerical_cols] = scaler.fit_transform(df_features[numerical_cols])
    print("Encoded categorical features and scaled numerical features.")

    X_train, X_test, y_train, y_test = train_test_split(
        df_features, target, test_size=0.3, random_state=42, stratify=target
    )

    # --- Train the SVM Model ---
    # The 'C' parameter is a regularization parameter. 1.0 is a good default.
    # 'kernel='linear'' is a good starting point for SVMs.
    print("\nTraining the SVM model...")
    model = SVC(kernel='linear', C=1.0, random_state=42)
    model.fit(X_train, y_train)
    print("Model training complete.")

    # --- Evaluate the Model ---
    print("\n--- SVM Model Evaluation ---")
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

if __name__ == '__main__':
    # Run this on your BALANCED master_dataset.csv
    feature_file = 'master_dataset.csv'
    train_svm(feature_file)