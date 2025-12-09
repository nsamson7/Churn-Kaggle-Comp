import pandas as pd

from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

def best_k(df,feature_list):
    X_sample = df[feature_list]
    y_sample = df['Churn']

    X_sample_train, X_sample_val, y_sample_train, y_sample_val = train_test_split(
        X_sample, y_sample, test_size=0.3, random_state=42, stratify=y_sample
    )

    k_values = [7, 9, 11,15]

    best_k = 3
    best_score = 0

    print(f"\nTesting {len(k_values)} K values...")

    for k in k_values:
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(n_neighbors=k, weights='distance', metric='manhattan', 
                                        n_jobs=-1, algorithm='ball_tree'))  # ball_tree is faster
        ])
        
        pipeline.fit(X_sample_train, y_sample_train)
        val_pred = pipeline.predict(X_sample_val)
        val_score = accuracy_score(y_sample_val, val_pred)
        
        print(f"  K={k:2d}: Validation Accuracy = {val_score:.4f}")
        
        if val_score > best_score:
            best_score = val_score
            best_k = k

    print(f"\n✓ Best K: {best_k}")
    return best_k


