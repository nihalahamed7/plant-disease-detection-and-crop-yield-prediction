"""
TRAINING SCRIPT: Yield Prediction Model
========================================
Train the crop yield prediction model using various ML algorithms.

Usage:
    python training/train_yield_predictor.py

Author: Smart AgroAI Team
Last Modified: January 2026
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import logging
import matplotlib.pyplot as plt

from config import YIELD_PREDICTION_CONFIG, DATA_PATHS
from inference.yield_prediction import CropYieldPredictor
from utils.utilities import (
    generate_evaluation_report, print_evaluation_report,
    plot_model_performance, save_model_info
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_yield_data(num_samples=500):
    """
    Create sample yield prediction data for demonstration.
    
    In production, this would load real data from your CSV file.
    """
    np.random.seed(42)
    
    crops = ['rice', 'wheat', 'corn', 'sugarcane', 'cotton', 'potato']
    
    data = {
        'crop_type': np.random.choice(crops, num_samples),
        'soil_nitrogen': np.random.uniform(20, 80, num_samples),
        'soil_phosphorus': np.random.uniform(10, 50, num_samples),
        'soil_potassium': np.random.uniform(100, 250, num_samples),
        'soil_ph': np.random.uniform(5.5, 8.0, num_samples),
        'rainfall': np.random.uniform(400, 1500, num_samples),
        'temperature': np.random.uniform(15, 35, num_samples),
        'humidity': np.random.uniform(30, 90, num_samples),
        'historical_yield': np.random.uniform(3000, 6000, num_samples),
    }
    
    # Generate target yield with some correlation to features
    yield_values = (
        4000 +  # Base yield
        data['soil_nitrogen'] * 20 +
        data['soil_phosphorus'] * 30 +
        data['soil_potassium'] * 5 +
        data['rainfall'] * 0.5 +
        (data['temperature'] - 25) * (-50) +  # Non-linear
        np.random.normal(0, 800, num_samples)  # Increased Noise to prevent 1.0 metrics
    )
    
    # Ensure positive yields
    yield_values = np.maximum(yield_values, 2000)
    
    data['yield_kg_per_hectare'] = yield_values
    
    df = pd.DataFrame(data)
    
    logger.info(f"Created sample dataset with {num_samples} samples")
    logger.info(f"\nDataset Statistics:")
    logger.info(f"\n{df.describe()}")
    
    return df


def train_model(model_type, X_train, X_test, y_train, y_test):
    """
    Train a specific model type.
    
    Args:
        model_type (str): Type of model
        X_train, X_test, y_train, y_test: Training/testing data
    
    Returns:
        tuple: (trained_model, metrics)
    """
    
    print(f"\n{'='*80}")
    print(f"Training {model_type.upper()} Model")
    print(f"{'='*80}\n")
    
    # Initialize
    predictor = CropYieldPredictor(model_type=model_type)
    
    # Train
    print("Training...")
    predictor.model.fit(X_train, y_train)
    print("✓ Training completed")
    
    # Evaluate
    print("\nEvaluating...")
    metrics = predictor.evaluate(X_test, y_test)
    
    # Print metrics
    print(f"\nResults:")
    print(f"  RMSE: {metrics['rmse']:.2f} kg/hectare")
    print(f"  MAE:  {metrics['mae']:.2f} kg/hectare")
    print(f"  R²:   {metrics['r2']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    
    return predictor, metrics


def compare_models():
    """
    Train and compare multiple model types.
    """
    
    print("\n" + "="*80)
    print("CROP YIELD PREDICTION - MODEL COMPARISON")
    print("="*80)
    
    # Create or load data
    print("\n" + "-"*80)
    print("Step 1: Preparing Data")
    print("-"*80)
    
    data_path = DATA_PATHS["yield_data"]
    
    if data_path.exists():
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
    else:
        print("Creating sample dataset for demonstration...")
        df = create_sample_yield_data(500)
        # Save for future use
        df.to_csv(data_path, index=False)
        logger.info(f"Sample data saved to {data_path}")
    
    print(f"✓ Data loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    # Prepare data for first model (to establish scaler and features)
    print("\nPreparing data...")
    predictor = CropYieldPredictor(model_type="xgboost")
    
    # Manual preparation for comparison
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    
    # Encode categorical
    df_encoded = pd.get_dummies(df, columns=['crop_type'], drop_first=True)
    
    X = df_encoded.drop('yield_kg_per_hectare', axis=1)
    y = df_encoded['yield_kg_per_hectare']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Data prepared")
    print(f"  Training samples: {X_train_scaled.shape[0]}")
    print(f"  Test samples: {X_test_scaled.shape[0]}")
    print(f"  Features: {X_train_scaled.shape[1]}")
    
    # Train multiple models
    print("\n" + "-"*80)
    print("Step 2: Training Models")
    print("-"*80)
    
    results = {}
    
    model_types = ["linear", "random_forest", "xgboost"]
    
    for model_type in model_types:
        try:
            predictor, metrics = train_model(
                model_type, X_train_scaled, X_test_scaled, y_train, y_test
            )
            results[model_type] = {
                'model': predictor,
                'metrics': metrics
            }
        except Exception as e:
            logger.error(f"Error training {model_type}: {str(e)}")
    
    # Compare results
    print("\n" + "-"*80)
    print("Step 3: Model Comparison")
    print("-"*80)
    
    comparison_df = pd.DataFrame({
        model: {
            'RMSE': results[model]['metrics']['rmse'],
            'MAE': results[model]['metrics']['mae'],
            'R²': results[model]['metrics']['r2'],
            'Accuracy': results[model]['metrics']['accuracy'],
            'Precision': results[model]['metrics']['precision'],
            'Recall': results[model]['metrics']['recall'],
            'F1 Score': results[model]['metrics']['f1']
        }
        for model in results.keys()
    }).T
    
    print("\nModel Comparison Results:")
    print(comparison_df.to_string())
    
    # Identify best model
    best_model_name = comparison_df['R²'].idxmax()
    best_r2 = comparison_df.loc[best_model_name, 'R²']
    
    print(f"\n✓ Best Model: {best_model_name.upper()} (R² = {best_r2:.4f})")
    
    # Save best model
    print("\n" + "-"*80)
    print("Step 4: Saving Best Model")
    print("-"*80)
    
    best_predictor = results[best_model_name]['model']
    best_predictor.scaler = scaler  # Attach scaler
    best_predictor.feature_names = X.columns.tolist()
    
    model_save_path = YIELD_PREDICTION_CONFIG["model_save_path"]
    best_predictor.save_model(str(model_save_path))
    
    # Save model info
    info_path = model_save_path.parent / (model_save_path.stem + "_info.json")
    save_model_info(best_predictor.model, f"yield_prediction_{best_model_name}", str(info_path))
    
    print("✓ Model saved")
    
    # Feature importance (if supported)
    print("\n" + "-"*80)
    print("Step 5: Feature Analysis")
    print("-"*80)
    
    if hasattr(best_predictor.model, 'feature_importances_'):
        print("\nTop 10 Important Features:")
        importance = best_predictor.feature_importance(top_k=10)
        for feature, score in importance.items():
            print(f"  {feature}: {score:.4f}")
    
    # Evaluation report
    print("\n" + "-"*80)
    print("Step 6: Evaluation Report")
    print("-"*80)
    
    metrics = results[best_model_name]['metrics']
    eval_report = generate_evaluation_report(
        metrics={
            'r2': metrics['r2'],
            'rmse': metrics['rmse'],
            'mae': metrics['mae'],
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1']
        },
        model_type=f"Yield Prediction ({best_model_name.upper()})",
        thresholds={
            'r2': 0.75,
            'rmse': 500,
            'mae': 400,
            'accuracy': 0.7,
            'precision': 0.7,
            'recall': 0.7,
            'f1': 0.7
        },
        save_path=Path("training/logs/yield_evaluation_report.json")
    )
    
    print_evaluation_report(eval_report)
    
    # Plotting
    print("\n" + "-"*80)
    print("Step 7: Visualization")
    print("-"*80)
    
    plot_model_comparison(comparison_df)
    plot_predictions_vs_actual(
        results[best_model_name]['metrics']['predictions'],
        results[best_model_name]['metrics']['actuals'],
        best_model_name
    )
    
    print("\n" + "="*80)
    print("✓ Yield Prediction Model Training Completed!")
    print("="*80 + "\n")
    
    return results


def plot_model_comparison(comparison_df):
    """Plot model comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    metrics = ['RMSE', 'MAE', 'R²']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        axes[idx].bar(comparison_df.index, comparison_df[metric], color=color, alpha=0.7)
        axes[idx].set_ylabel(metric)
        axes[idx].set_title(f'Model Comparison: {metric}')
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = Path("training/logs/model_comparison.png")
    plt.savefig(str(plot_path), dpi=300, bbox_inches='tight')
    logger.info(f"Model comparison plot saved to {plot_path}")
    plt.show()


def plot_predictions_vs_actual(predictions, actuals, model_name):
    """Plot predictions vs actual values."""
    plt.figure(figsize=(10, 6))
    
    plt.scatter(actuals, predictions, alpha=0.5, color='steelblue', edgecolor='black')
    
    # Perfect prediction line
    min_val = min(actuals.min(), predictions.min())
    max_val = max(actuals.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Yield (kg/hectare)')
    plt.ylabel('Predicted Yield (kg/hectare)')
    plt.title(f'{model_name.upper()} - Predictions vs Actual')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = Path("training/logs") / f"predictions_vs_actual_{model_name}.png"
    plt.savefig(str(plot_path), dpi=300, bbox_inches='tight')
    logger.info(f"Predictions vs actual plot saved to {plot_path}")
    plt.show()


if __name__ == "__main__":
    try:
        results = compare_models()
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise
