import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os
import json
from datetime import datetime

# Load dataset
data = pd.read_csv("data/dataset.csv")

# Features and target
X = data.drop("target", axis=1)
y = data["target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train multiple models
models = {
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    "LinearRegression": LinearRegression(),
    "SVR": SVR(kernel='rbf')
}

best_model = None
best_score = -float('inf')
model_metrics = {}

# Use fewer folds for small dataset
cv_folds = min(3, len(X_train) - 1) if len(X_train) > 1 else 2

for name, model in models.items():
    try:
        # Cross-validation (skip if dataset too small)
        if len(X_train) > cv_folds:
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='r2')
            mean_cv_score = cv_scores.mean()
            cv_std = cv_scores.std()
        else:
            mean_cv_score = 0
            cv_std = 0

        # Train and test
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = {
            "mse": mean_squared_error(y_test, y_pred),
            "mae": mean_absolute_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred),
            "cv_r2_mean": mean_cv_score,
            "cv_r2_std": cv_std
        }

        model_metrics[name] = metrics

        # Use test R² for model selection since CV might not work with small data
        if metrics['r2'] > best_score:
            best_score = metrics['r2']
            best_model = model

    except Exception as e:
        print(f"Error training {name}: {e}")
        continue

print("Model Performance Comparison:")
for name, metrics in model_metrics.items():
    cv_info = f", CV R² = {metrics['cv_r2_mean']:.4f} ± {metrics['cv_r2_std']:.4f}" if metrics['cv_r2_mean'] != 0 else ""
    print(f"{name}: R² = {metrics['r2']:.4f}{cv_info}")

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Save best model
model_path = "models/model.pkl"
pickle.dump(best_model, open(model_path, "wb"))

# Save model metrics
metrics_path = "models/metrics.json"
with open(metrics_path, 'w') as f:
    json.dump({
        "best_model": type(best_model).__name__,
        "metrics": model_metrics,
        "training_date": datetime.now().isoformat(),
        "dataset_size": len(data),
        "features": list(X.columns)
    }, f, indent=2)

print(f"\nBest model ({type(best_model).__name__}) trained and saved successfully!")
print(f"Model saved to: {model_path}")
print(f"Metrics saved to: {metrics_path}")