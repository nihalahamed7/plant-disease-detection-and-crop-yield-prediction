"""
UTILITY FUNCTIONS
=================
Helper functions for data processing, visualization, and model management.

Author: Smart AgroAI Team
Last Modified: January 2026
"""

import os
import logging
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

logger = logging.getLogger(__name__)


# ============================================================================
# DATA UTILITIES
# ============================================================================
def create_directory_structure(base_path):
    """Create complete project directory structure."""
    directories = [
        "data/raw_images",
        "data/processed_images",
        "data/datasets",
        "models",
        "training/checkpoints",
        "training/logs",
        "inference",
        "app",
        "utils",
    ]
    
    for directory in directories:
        full_path = Path(base_path) / directory
        full_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {full_path}")


def setup_logging(log_file=None, level=logging.INFO):
    """
    Configure logging for the project.
    
    Args:
        log_file (str): Path to log file
        level: Logging level
    """
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format=log_format,
        handlers=handlers
    )
    
    logger.info("Logging configured")


# ============================================================================
# IMAGE UTILITIES
# ============================================================================
def preprocess_image(image_path, target_size=(224, 224)):
    """
    Preprocess image for model input.
    
    Args:
        image_path (str): Path to image
        target_size (tuple): Target size for resizing
    
    Returns:
        np.ndarray: Preprocessed image
    """
    from PIL import Image
    
    img = Image.open(image_path).convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img) / 255.0
    
    return img_array


def batch_preprocess_images(image_dir, target_size=(224, 224)):
    """
    Preprocess multiple images.
    
    Args:
        image_dir (str): Directory containing images
        target_size (tuple): Target size
    
    Yields:
        tuple: (image_array, filename)
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.PNG'}
    
    for filename in os.listdir(image_dir):
        if Path(filename).suffix in image_extensions:
            image_path = Path(image_dir) / filename
            try:
                img_array = preprocess_image(str(image_path), target_size)
                yield img_array, filename
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")


def augment_image(image_array, rotation_range=20, shift_range=0.2):
    """
    Apply data augmentation to image.
    
    Args:
        image_array (np.ndarray): Input image
        rotation_range (int): Rotation range in degrees
        shift_range (float): Shift range as fraction
    
    Returns:
        np.ndarray: Augmented image
    """
    from scipy import ndimage
    
    # Random rotation
    angle = np.random.uniform(-rotation_range, rotation_range)
    image_array = ndimage.rotate(image_array, angle, reshape=False)
    
    # Random shift
    shift_x = int(image_array.shape[0] * np.random.uniform(-shift_range, shift_range))
    shift_y = int(image_array.shape[1] * np.random.uniform(-shift_range, shift_range))
    image_array = ndimage.shift(image_array, (shift_x, shift_y, 0))
    
    return image_array


# ============================================================================
# DATA ANALYSIS UTILITIES
# ============================================================================
def analyze_disease_distribution(predictions_df):
    """
    Analyze distribution of detected diseases.
    
    Args:
        predictions_df (pd.DataFrame): DataFrame with predictions
    
    Returns:
        dict: Statistics
    """
    disease_counts = predictions_df['disease'].value_counts()
    
    stats = {
        "total_samples": len(predictions_df),
        "unique_diseases": len(disease_counts),
        "disease_distribution": disease_counts.to_dict(),
        "most_common": disease_counts.index[0],
        "most_common_count": disease_counts.iloc[0]
    }
    
    return stats


def calculate_yield_statistics(yield_df):
    """
    Calculate yield statistics.
    
    Args:
        yield_df (pd.DataFrame): DataFrame with yield predictions
    
    Returns:
        dict: Statistics
    """
    stats = {
        "mean_yield": float(yield_df['predicted_yield'].mean()),
        "std_yield": float(yield_df['predicted_yield'].std()),
        "min_yield": float(yield_df['predicted_yield'].min()),
        "max_yield": float(yield_df['predicted_yield'].max()),
        "median_yield": float(yield_df['predicted_yield'].median()),
        "high_risk_count": len(yield_df[yield_df['risk_level'] == 'high']),
        "medium_risk_count": len(yield_df[yield_df['risk_level'] == 'medium']),
        "low_risk_count": len(yield_df[yield_df['risk_level'] == 'low'])
    }
    
    return stats


# ============================================================================
# VISUALIZATION UTILITIES
# ============================================================================
def plot_disease_distribution(disease_counts, save_path=None):
    """
    Plot disease distribution.
    
    Args:
        disease_counts (dict): Disease counts
        save_path (str): Path to save plot
    """
    plt.figure(figsize=(12, 6))
    
    diseases = list(disease_counts.keys())[:10]
    counts = [disease_counts[d] for d in diseases]
    
    plt.bar(diseases, counts, color='steelblue')
    plt.xlabel('Disease Type')
    plt.ylabel('Count')
    plt.title('Distribution of Detected Diseases (Top 10)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Plot saved to {save_path}")
    
    return plt.gcf()


def plot_yield_distribution(yield_data, save_path=None):
    """
    Plot yield distribution.
    
    Args:
        yield_data (np.ndarray): Yield values
        save_path (str): Path to save plot
    """
    plt.figure(figsize=(12, 6))
    
    plt.hist(yield_data, bins=30, color='green', alpha=0.7, edgecolor='black')
    plt.axvline(np.mean(yield_data), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(yield_data):.0f}')
    plt.axvline(np.median(yield_data), color='orange', linestyle='--', linewidth=2, label=f'Median: {np.median(yield_data):.0f}')
    
    plt.xlabel('Yield (kg/hectare)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Predicted Crop Yield')
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Plot saved to {save_path}")
    
    return plt.gcf()


def plot_model_performance(metrics, model_type, save_path=None):
    """
    Plot model performance metrics.
    
    Args:
        metrics (dict): Performance metrics
        model_type (str): Type of model
        save_path (str): Path to save plot
    """
    plt.figure(figsize=(10, 6))
    
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    colors = ['green' if v > 0.8 else 'orange' if v > 0.6 else 'red' for v in metric_values]
    
    plt.bar(metric_names, metric_values, color=colors, alpha=0.7, edgecolor='black')
    plt.ylabel('Score')
    plt.title(f'{model_type} Model Performance')
    plt.ylim(0, 1)
    plt.xticks(rotation=45, ha='right')
    plt.axhline(0.8, color='green', linestyle='--', alpha=0.5, label='Excellent (0.8)')
    plt.axhline(0.6, color='orange', linestyle='--', alpha=0.5, label='Good (0.6)')
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Plot saved to {save_path}")
    
    return plt.gcf()


def plot_confusion_matrix(y_true, y_pred, labels=None, save_path=None):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Label names
        save_path: Path to save plot
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Confusion matrix saved to {save_path}")
    
    return plt.gcf()


# ============================================================================
# MODEL UTILITIES
# ============================================================================
def save_model_info(model, model_type, save_path):
    """
    Save model information and metadata.
    
    Args:
        model: Trained model
        model_type (str): Type of model
        save_path (str): Path to save metadata
    """
    info = {
        "model_type": model_type,
        "created_at": datetime.now().isoformat(),
        "model_name": str(model.__class__.__name__),
    }
    
    if hasattr(model, 'n_estimators'):
        info["n_estimators"] = model.n_estimators
    if hasattr(model, 'max_depth'):
        info["max_depth"] = model.max_depth
    
    with open(save_path, 'w') as f:
        json.dump(info, f, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    
    logger.info(f"Model info saved to {save_path}")


def load_model_info(info_path):
    """Load model metadata."""
    with open(info_path, 'r') as f:
        info = json.load(f)
    return info


# ============================================================================
# EVALUATION UTILITIES
# ============================================================================
def generate_evaluation_report(metrics, model_type, thresholds, save_path=None):
    """
    Generate comprehensive evaluation report.
    
    Args:
        metrics (dict): Model metrics
        model_type (str): Type of model
        thresholds (dict): Acceptable thresholds
        save_path (str): Path to save report
    
    Returns:
        dict: Evaluation report
    """
    report = {
        "model_type": model_type,
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
        "evaluation": {}
    }
    
    # Compare against thresholds
    for metric, value in metrics.items():
        if metric in thresholds:
            threshold = thresholds[metric]
            passed = value >= threshold
            report["evaluation"][metric] = {
                "value": value,
                "threshold": threshold,
                "passed": passed,
                "status": "✓ PASS" if passed else "✗ FAIL"
            }
    
    # Calculate overall pass/fail
    all_passed = all(eval["passed"] for eval in report["evaluation"].values())
    report["overall_status"] = "✓ PASS" if all_passed else "✗ FAIL"
    
    if save_path:
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
        logger.info(f"Evaluation report saved to {save_path}")
    
    return report


def print_evaluation_report(report):
    """Print evaluation report in readable format."""
    print("\n" + "="*80)
    print(f"EVALUATION REPORT - {report['model_type']}")
    print("="*80)
    print(f"Timestamp: {report['timestamp']}\n")
    
    print("METRICS:")
    for metric, eval_data in report["evaluation"].items():
        status = eval_data["status"]
        value = eval_data["value"]
        threshold = eval_data["threshold"]
        print(f"  {metric:15} {status:12} (Value: {value:.4f}, Threshold: {threshold:.4f})")
    
    print("\n" + "="*80)
    print(f"OVERALL: {report['overall_status']}")
    print("="*80 + "\n")


# ============================================================================
# EXPORT UTILITIES
# ============================================================================
def export_predictions_csv(predictions, output_path):
    """
    Export predictions to CSV.
    
    Args:
        predictions (list): List of prediction dictionaries
        output_path (str): Path to save CSV
    """
    df = pd.DataFrame(predictions)
    df.to_csv(output_path, index=False)
    logger.info(f"Predictions exported to {output_path}")


def export_recommendations_json(recommendations, output_path):
    """
    Export recommendations to JSON.
    
    Args:
        recommendations (dict): Recommendations dictionary
        output_path (str): Path to save JSON
    """
    with open(output_path, 'w') as f:
        json.dump(recommendations, f, indent=2, default=str)
    logger.info(f"Recommendations exported to {output_path}")


if __name__ == "__main__":
    print("Smart AgroAI - Utility Functions")
    print("Import this module to use utility functions in your scripts.")
