"""
CONFUSION MATRIX GENERATOR - Smart AgroAI
==========================================
Generates confusion matrices for both project modules:
  1. Crop Yield Prediction (Risk Level Classification: Low / Medium / High)
  2. Plant Disease Detection (MobileNetV2 - PlantVillage)

Usage:
    python generate_confusion_matrix.py

Author: Smart AgroAI Team
"""

import os
import sys
import io

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score
)
import json

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_DIR = project_root / "data"
OUTPUT_DIR = DATA_DIR
YIELD_DATA_PATH = DATA_DIR / "yield_data.csv"

# Risk level thresholds (from yield_prediction.py)
# Low risk: yield > 5500
# Medium risk: 4500 < yield <= 5500
# High risk: yield <= 4500
RISK_THRESHOLDS = {"low": 5500, "medium": 4500}

RISK_LABELS = ["High Risk", "Medium Risk", "Low Risk"]
RISK_COLORS = {
    "High Risk": "#E74C3C",
    "Medium Risk": "#F39C12",
    "Low Risk": "#2ECC71"
}


def get_risk_class(values):
    """Classify yield values into risk categories."""
    return np.where(
        values > RISK_THRESHOLDS["low"], "Low Risk",
        np.where(values > RISK_THRESHOLDS["medium"], "Medium Risk", "High Risk")
    )


def load_and_prepare_yield_data():
    """Load yield data and prepare train/test splits."""
    print("\n[*] Loading yield data...")
    df = pd.read_csv(YIELD_DATA_PATH)
    print(f"   [OK] Loaded {df.shape[0]} samples, {df.shape[1]} columns")

    # One-hot encode crop_type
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

    print(f"   [OK] Train: {X_train_scaled.shape[0]} | Test: {X_test_scaled.shape[0]}")
    return X_train_scaled, X_test_scaled, y_train, y_test


def train_yield_models(X_train, X_test, y_train, y_test):
    """Train all 3 yield prediction models and return predictions."""
    try:
        import xgboost as xgb
        has_xgboost = True
    except ImportError:
        has_xgboost = False
        print("   [!] XGBoost not installed, skipping...")

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=20,
            min_samples_split=5, random_state=42, n_jobs=-1
        ),
    }

    if has_xgboost:
        models["XGBoost"] = xgb.XGBRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=6,
            min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0
        )

    results = {}

    for name, model in models.items():
        print(f"\n[>] Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        y_test_class = get_risk_class(y_test.values)
        y_pred_class = get_risk_class(y_pred)

        cm = confusion_matrix(y_test_class, y_pred_class, labels=RISK_LABELS)
        acc = accuracy_score(y_test_class, y_pred_class)
        prec = precision_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
        rec = recall_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
        f1 = f1_score(y_test_class, y_pred_class, average='weighted', zero_division=0)

        results[name] = {
            "cm": cm,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "y_test_class": y_test_class,
            "y_pred_class": y_pred_class,
            "report": classification_report(
                y_test_class, y_pred_class,
                labels=RISK_LABELS, zero_division=0
            )
        }

        print(f"   [OK] Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

    return results


def plot_single_confusion_matrix(cm, labels, title, save_path, metrics=None):
    """Plot a single confusion matrix with professional styling."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Color palette
    cmap = sns.color_palette("Blues", as_cmap=True)

    sns.heatmap(
        cm, annot=True, fmt='d', cmap=cmap,
        xticklabels=labels, yticklabels=labels,
        linewidths=2, linecolor='white',
        square=True, ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
        cbar_kws={"shrink": 0.8}
    )

    ax.set_xlabel("Predicted Label", fontsize=13, fontweight='bold', labelpad=12)
    ax.set_ylabel("True Label", fontsize=13, fontweight='bold', labelpad=12)
    ax.set_title(title, fontsize=15, fontweight='bold', pad=16)
    ax.tick_params(axis='both', labelsize=11)

    # Add metrics as subtitle
    if metrics:
        subtitle = (
            f"Accuracy: {metrics['accuracy']:.2%}  |  "
            f"Precision: {metrics['precision']:.2%}  |  "
            f"Recall: {metrics['recall']:.2%}  |  "
            f"F1: {metrics['f1']:.2%}"
        )
        ax.text(
            0.5, -0.18, subtitle,
            transform=ax.transAxes, ha='center', va='top',
            fontsize=10, color='#555555',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#F0F4F8', edgecolor='#CBD5E0')
        )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   [SAVED] {save_path}")


def plot_normalized_confusion_matrix(cm, labels, title, save_path, metrics=None):
    """Plot normalized confusion matrix (percentages)."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Normalize
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)  # handle division by zero

    cmap = sns.color_palette("YlOrRd", as_cmap=True)

    sns.heatmap(
        cm_norm, annot=True, fmt='.1%', cmap=cmap,
        xticklabels=labels, yticklabels=labels,
        linewidths=2, linecolor='white',
        square=True, ax=ax, vmin=0, vmax=1,
        annot_kws={"size": 14, "weight": "bold"},
        cbar_kws={"shrink": 0.8, "format": "%.0f%%"}
    )

    ax.set_xlabel("Predicted Label", fontsize=13, fontweight='bold', labelpad=12)
    ax.set_ylabel("True Label", fontsize=13, fontweight='bold', labelpad=12)
    ax.set_title(title + " (Normalized)", fontsize=15, fontweight='bold', pad=16)
    ax.tick_params(axis='both', labelsize=11)

    if metrics:
        subtitle = (
            f"Accuracy: {metrics['accuracy']:.2%}  |  "
            f"Precision: {metrics['precision']:.2%}  |  "
            f"Recall: {metrics['recall']:.2%}  |  "
            f"F1: {metrics['f1']:.2%}"
        )
        ax.text(
            0.5, -0.18, subtitle,
            transform=ax.transAxes, ha='center', va='top',
            fontsize=10, color='#555555',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFF5F0', edgecolor='#FEB2B2')
        )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"   [SAVED] {save_path}")


def plot_combined_yield_confusion_matrices(results):
    """Plot all yield model confusion matrices side-by-side."""
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6))

    if n_models == 1:
        axes = [axes]

    cmap = sns.color_palette("Blues", as_cmap=True)

    for idx, (name, data) in enumerate(results.items()):
        ax = axes[idx]
        cm = data["cm"]

        sns.heatmap(
            cm, annot=True, fmt='d', cmap=cmap,
            xticklabels=RISK_LABELS, yticklabels=RISK_LABELS,
            linewidths=2, linecolor='white',
            square=True, ax=ax,
            annot_kws={"size": 13, "weight": "bold"},
            cbar=False
        )

        ax.set_xlabel("Predicted Label", fontsize=11, fontweight='bold')
        ax.set_ylabel("True Label" if idx == 0 else "", fontsize=11, fontweight='bold')
        ax.set_title(
            f"{name}\nAcc: {data['accuracy']:.2%} | F1: {data['f1']:.2%}",
            fontsize=12, fontweight='bold', pad=10
        )
        ax.tick_params(axis='both', labelsize=9)

    fig.suptitle(
        "Smart AgroAI — Crop Yield Risk Classification\nConfusion Matrix Comparison",
        fontsize=16, fontweight='bold', y=1.04
    )

    plt.tight_layout()
    save_path = OUTPUT_DIR / "yield_confusion_matrix_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\n   [SAVED] Combined plot saved: {save_path}")


def generate_yield_confusion_matrices():
    """Main pipeline: generate all yield prediction confusion matrices."""
    print("\n" + "=" * 70)
    print("  MODULE 1: CROP YIELD PREDICTION — CONFUSION MATRICES")
    print("=" * 70)

    X_train, X_test, y_train, y_test = load_and_prepare_yield_data()
    results = train_yield_models(X_train, X_test, y_train, y_test)

    # Individual plots
    for name, data in results.items():
        safe_name = name.lower().replace(" ", "_")
        metrics = {k: data[k] for k in ['accuracy', 'precision', 'recall', 'f1']}

        # Raw counts
        plot_single_confusion_matrix(
            data["cm"], RISK_LABELS,
            f"Smart AgroAI — {name}\nYield Risk Classification",
            OUTPUT_DIR / f"yield_cm_{safe_name}.png",
            metrics
        )

        # Normalized
        plot_normalized_confusion_matrix(
            data["cm"], RISK_LABELS,
            f"Smart AgroAI — {name}\nYield Risk Classification",
            OUTPUT_DIR / f"yield_cm_{safe_name}_normalized.png",
            metrics
        )

        # Save classification report
        report_path = OUTPUT_DIR / f"yield_classification_report_{safe_name}.txt"
        with open(report_path, 'w') as f:
            f.write(f"Smart AgroAI - {name} Classification Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(data["report"])
        print(f"   [REPORT] {report_path}")

    # Combined comparison plot
    plot_combined_yield_confusion_matrices(results)

    # Save summary metrics JSON
    summary = {}
    for name, data in results.items():
        summary[name] = {
            "accuracy": round(data["accuracy"], 4),
            "precision": round(data["precision"], 4),
            "recall": round(data["recall"], 4),
            "f1_score": round(data["f1"], 4),
            "confusion_matrix": data["cm"].tolist()
        }

    summary_path = OUTPUT_DIR / "yield_confusion_matrix_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n   [JSON] Summary: {summary_path}")

    return results


def generate_disease_detection_summary():
    """
    Summarize existing disease detection confusion matrix info.
    The confusion matrix images already exist; this prints a summary.
    """
    print("\n" + "=" * 70)
    print("  MODULE 2: PLANT DISEASE DETECTION — CONFUSION MATRIX SUMMARY")
    print("=" * 70)

    cm_path = DATA_DIR / "confusion_matrix.png"
    cm_norm_path = DATA_DIR / "confusion_matrix_normalized.png"
    metrics_path = DATA_DIR / "confusion_matrix_metrics.json"
    report_path = DATA_DIR / "classification_report.txt"

    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        print(f"\n[METRICS] Disease Detection (MobileNetV2 - PlantVillage):")
        print(f"   Accuracy:     {metrics['accuracy']:.4f}")
        print(f"   Precision:    {metrics['precision']:.4f}")
        print(f"   Recall:       {metrics['recall']:.4f}")
        print(f"   F1 Score:     {metrics['f1_score']:.4f}")
        print(f"   Test Samples: {metrics['num_test_samples']}")
        print(f"   Classes:      {metrics['num_classes']}")

    if cm_path.exists():
        print(f"\n   [OK] Confusion Matrix:            {cm_path}")
    if cm_norm_path.exists():
        print(f"   [OK] Normalized Confusion Matrix:  {cm_norm_path}")
    if report_path.exists():
        print(f"   [OK] Classification Report:        {report_path}")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  SMART AGROAI - CONFUSION MATRIX GENERATOR")
    print("=" * 70)

    # Module 1: Yield Prediction Confusion Matrices
    yield_results = generate_yield_confusion_matrices()

    # Module 2: Disease Detection Summary
    generate_disease_detection_summary()

    print("\n" + "=" * 70)
    print("  [DONE] ALL CONFUSION MATRICES GENERATED SUCCESSFULLY!")
    print("=" * 70)

    print("\nOutput files in:", OUTPUT_DIR)
    print("\n  Yield Prediction:")
    for name in yield_results:
        safe_name = name.lower().replace(" ", "_")
    print("    • yield_confusion_matrix_comparison.png")
    print("    • yield_confusion_matrix_summary.json")

    print("\n  Disease Detection (pre-existing):")
    print("    • confusion_matrix.png")
    print("    • confusion_matrix_normalized.png")
    print("    • classification_report.txt")
    print()
