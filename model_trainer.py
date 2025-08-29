# model_trainer.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

def train_decision_tree(csv_path):
    """
    Loads the feature data, preprocesses it, and trains a Decision Tree classifier.
    """
    # 1. Load the Dataset
    try:
        df = pd.read_csv(csv_path)
        print("Dataset loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Dataset not found at {csv_path}")
        return

    # Drop non-feature columns that we won't use for training
    df_features = df.drop(['src_ip', 'src_port', 'dst_ip', 'dst_port', 'label'], axis=1)
    
    # Define our target variable
    target = df['label']

    # 2. Preprocess the Data (Handle Categorical Features)
    # We use LabelEncoder to convert text columns into numbers.
    encoders = {}
    for column in ['protocol', 'fsm_state_sequence']:
        encoder = LabelEncoder()
        df_features[column] = encoder.fit_transform(df_features[column])
        encoders[column] = encoder
        print(f"Encoded column '{column}'.")

    # 3. Split Data into Training and Testing Sets
    # test_size=0.3 means 30% of data is for testing, 70% for training.
    # random_state ensures the split is the same every time we run the script.
    X_train, X_test, y_train, y_test = train_test_split(
        df_features, target, test_size=0.3, random_state=42, stratify=target
    )
    print(f"\nData split into training ({len(X_train)} rows) and testing ({len(X_test)} rows) sets.")

    # 4. Train the Decision Tree Model
    print("Training the Decision Tree model...")
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    print("Model training complete.")

    # 5. Evaluate the Model
    print("\n--- Model Evaluation ---")
    predictions = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    
    print("\nClassification Report:")
    # This report shows precision, recall, and f1-score for each class.
    print(classification_report(y_test, predictions))

if __name__ == '__main__':
    # Since you've only processed one pcap file, all your labels are the same.
    # This means the model will get 100% accuracy, but it hasn't learned anything useful yet.
    # This is EXPECTED. Once you process more pcap files with different labels,
    # this script will show you the real performance.
    feature_file = 'master_dataset.csv'
    train_decision_tree(feature_file)