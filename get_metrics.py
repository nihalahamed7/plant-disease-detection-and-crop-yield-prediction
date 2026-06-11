import os
import sys
import pandas as pd
from pathlib import Path

project_root = Path("c:/minor project")
sys.path.insert(0, str(project_root))

from training.train_yield_predictor import create_sample_yield_data, train_model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import logging
logging.getLogger().setLevel(logging.ERROR)

df = create_sample_yield_data(500)
df_encoded = pd.get_dummies(df, columns=['crop_type'], drop_first=True)
X = df_encoded.drop('yield_kg_per_hectare', axis=1)
y = df_encoded['yield_kg_per_hectare']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}
for m in ["linear", "random_forest", "xgboost"]:
    predictor, metrics = train_model(m, X_train_scaled, X_test_scaled, y_train, y_test)
    results[m] = metrics

comparison_df = pd.DataFrame({
    model: {
        'RMSE': results[model]['rmse'],
        'MAE': results[model]['mae'],
        'R²': results[model]['r2'],
        'Accuracy': results[model]['accuracy'],
        'Precision': results[model]['precision'],
        'Recall': results[model]['recall'],
        'F1 Score': results[model]['f1']
    }
    for model in results.keys()
}).T

comparison_df.to_csv("c:/minor project/temp_metrics.csv")
print("Saved")
