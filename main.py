from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.models.train_model import train_model, cross_validate
from src.models.hyperparameter_search import best_k
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os


def main() -> None:
    #features used to find the best model and predict with the highest accuracy
    feature_columns = [
    'Age', 'Tenure', 'Usage Frequency', 'Support Calls',
    'Last Interaction', 'Gender_Female',
    'Usage_per_month', 'Support_per_month', 'Spend_per_month',
    'Low_Usage', 
    'Many_Support_Calls', 
    'New_Customer','Old_User'
    ]

    print("---Loading data...")
    print()
    raw_train_df = load_dataset("data/raw/train2.csv")
    raw_test_df = load_dataset("data/raw/test2.csv")
    
    # Print shape of the raw dataset
    print(f"Raw training dataset shape: {raw_train_df.shape}")
    print(f"Raw test dataset shape: {raw_test_df.shape}")
    print()

    print("---Cleaning data...")
    print()
    #clean_df = clean_dataset(raw_df)
    train_churn = clean_dataset(raw_train_df)
    #train_sample = clean_and_engineer_features(train_churn)
    test_churn = clean_dataset(raw_test_df)

    #Save cleaned datasets into a csv file and store into the processed directory
    os.makedirs("./data/processed", exist_ok=True)
    processed_path_for_train = "./data/processed/train_churn_cleaned.csv"
    processed_path_for_test = "./data/processed/test_churn_cleaned.csv"

    train_churn.to_csv(processed_path_for_train, index=False)
    print(f"Cleaned training data saved to {processed_path_for_train}")

    test_churn.to_csv(processed_path_for_test, index=False)
    print(f"Cleaned test data saved to {processed_path_for_test}")

    print(f"Cleaned training dataset shape: {train_churn.shape}")
    print(f"Cleaned test dataset shape: {test_churn.shape}")
    print()

    # Add categorical (one-hot encoded)
    sub_cols = [col for col in train_churn.columns if col.startswith('Sub_')]
    contract_cols = [col for col in train_churn.columns if col.startswith('Contract_')]
    feature_columns.extend(sub_cols)
    feature_columns.extend(contract_cols)

    print("---Training models...")
    print()
    #find the best k value with the highest accuracy and then use that to train the knn model
    best_k_value = best_k(train_churn, feature_columns)
    knn_model, X_train, y_train = train_model(train_churn, best_k_value, feature_columns)
    
    print("---Cross Validation...")
    print()
    #cross validate the training data and predict on that model
    knn_val_model, X_val, y_val = cross_validate(X_train, y_train, best_k_value)

    y_val_pred = knn_val_model.predict(X_val)
    y_val_proba = knn_val_model.predict_proba(X_val)[:, 1]

    val_accuracy = accuracy_score(y_val, y_val_pred)
    roc_score = roc_auc_score(y_val, y_val_proba)

    print("\nClassification Report:")
    print(classification_report(y_val, y_val_pred))

    print(f"---Testing final model...")
    X_test = test_churn[feature_columns]
    print(f"Test set size: {len(X_test)}")

    y_test_proba = knn_val_model.predict_proba(X_test)[:, 1]
   
    print(f"\nMean churn probability: {y_test_proba.mean():.4f}")
    print()

    print(f"---Creating Submission File...")
    print()
    submission = pd.DataFrame({
    'CustomerID': test_churn['CustomerID'],
    'Churn': y_test_proba
    })

    submission.to_csv('submission.csv', index=False)
    print(f"\n✓ Submission saved as 'submission.csv'")   
    print()

    print(f"---Summary...") 
    print()
    print(f"Best K: {best_k_value}")
    print(f"Features: {len(feature_columns)}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation ROC AUC: {roc_score:.4f}")

    cm = confusion_matrix(y_val, y_val_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Best Model Confusion Matrix")
    plt.xlabel("Predicted (validation)")
    plt.ylabel("Actual (validation)")
    plt.tight_layout()
    plt.show()

    print("Done.")


if __name__ == "__main__":
    main()