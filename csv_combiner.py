# csv_combiner.py
import pandas as pd
import glob

# Find all CSV files in the current directory that end with '_features.csv'
# Make sure your feature CSVs are in the same folder as this script.
# (e.g., browsing_features.csv, email_features.csv, etc.)
feature_files = glob.glob('*_features.csv') 

# Create a list to hold the dataframes
df_list = []

print(f"Found files to merge: {feature_files}")

for file in feature_files:
    df = pd.read_csv(file)
    df_list.append(df)
    print(f"Loaded {file} with {len(df)} rows.")

# Concatenate all dataframes into one
combined_df = pd.concat(df_list, ignore_index=True)

# Save the master dataset
combined_df.to_csv('master_dataset.csv', index=False)

print(f"\nSuccessfully combined all files into 'master_dataset.csv'.")
print(f"Total rows in master dataset: {len(combined_df)}")
print("\nValue counts for each label:")
print(combined_df['label'].value_counts())