import os
import pandas as pd
from .load_data import load_dataset
from src.features.build_features import feature_engineering


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
   df = df.copy()
    
   # Used the median for handling missing values
   # Started with the mean but switched it to the median
   df['Tenure'] = df['Tenure'].fillna(df['Tenure'].median())
   df['Support Calls'] = df['Support Calls'].replace('none', 0)
   df['Support Calls'] = pd.to_numeric(df['Support Calls'], errors='coerce').fillna(0).astype(int)
   df['Last Interaction'] = df['Last Interaction'].fillna(df['Last Interaction'].median())
   df['Usage Frequency'] = df['Usage Frequency'].fillna(df['Usage Frequency'].median())

   # One-hot encode using pd.get_dummies
   # pd.get_dummies one-hot encodes categorical variables 
   df = pd.concat([df, pd.get_dummies(df['Subscription Type'], prefix='Sub')], axis=1)
   df = pd.concat([df, pd.get_dummies(df['Contract Length'], prefix='Contract')], axis=1)

   engineered_features_included_df = feature_engineering(df)
   
   return engineered_features_included_df


if __name__ == "__main__":
    # Load the raw dataset
    raw = load_dataset("data/raw/train2.csv")
    # Clean the dataset
    cleaned = clean_dataset(raw)
    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)
    # Save the cleaned data
    processed_path = "data/processed/train_churn_clean.csv"
    cleaned.to_csv(processed_path, index=False)
    print(f"Cleaned data saved to {processed_path}")