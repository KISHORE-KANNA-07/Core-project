# model_saver.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import joblib

def save_model(csv_path):
    """
    Loads the full dataset, preprocesses it, trains the final model,
    and saves it to a file.
    """
    df = pd.read_csv(csv_path)
    print("Dataset loaded.")

    # We need to save the encoders too!
    encoders = {}
    for column in ['protocol', 'fsm_state_sequence', 'label']:
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column])
        encoders[column] = encoder
    
    # Save the fitted encoders to a file
    joblib.dump(encoders, 'encoders.joblib')
    print("Saved the data encoders to 'encoders.joblib'.")

    # Prepare data for final training
    X = df.drop(['src_ip', 'src_port', 'dst_ip', 'dst_port', 'label'], axis=1)
    y = df['label']

    # Train the model on ALL available data
    print("Training final Decision Tree model on the full dataset...")
    final_model = DecisionTreeClassifier(random_state=42)
    final_model.fit(X, y)
    print("Final model training complete.")

    # Save the trained model to a file
    joblib.dump(final_model, 'traffic_classifier_model.joblib')
    print("Successfully saved the trained model to 'traffic_classifier_model.joblib'!")

if __name__ == '__main__':
    feature_file = 'master_dataset.csv'
    save_model(feature_file)