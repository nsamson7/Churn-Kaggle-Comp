import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


def train_model(df,k,feature_columns):
    X_full = df[feature_columns]
    y_full = df['Churn']

    print(f"Training on {len(X_full)} samples...")

    final_model = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=k, weights='distance', metric='manhattan',
                                    n_jobs=-1, algorithm='ball_tree'))
    ])

    final_model.fit(X_full, y_full)
    return final_model, X_full, y_full

def cross_validate(X_full, y_full,k):
    X_train, X_val, y_train, y_val = train_test_split(
    X_full, y_full, test_size=0.3, random_state=42, stratify=y_full
    )

    val_model = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=k, weights='distance', metric='manhattan',
                                    n_jobs=-1, algorithm='ball_tree'))
    ])

    val_model.fit(X_train, y_train)
    return val_model, X_val, y_val

