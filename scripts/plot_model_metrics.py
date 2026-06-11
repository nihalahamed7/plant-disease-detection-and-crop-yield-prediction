"""
plot_model_metrics.py

Utility to plot model training history or evaluate a saved Keras model and produce metric graphs

Usage examples (run from project root c:\minor project):

# Plot from a saved history JSON or pickle that contains a dict like {'loss': [...], 'val_loss': [...], 'accuracy': [...], 'val_accuracy': [...]}:
python scripts/plot_model_metrics.py --history path/to/history.json --output_dir outputs

# Evaluate a saved Keras .h5 model on a directory of test images organized by class (flow_from_directory style):
python scripts/plot_model_metrics.py --model models/disease_detector_model.h5 --test_dir data/plantvillage_test --img_size 224 --batch_size 32 --output_dir outputs

The script will save PNG plots into the output_dir (creates it if missing) and print evaluation results to the terminal.

Dependencies: tensorflow (or keras), matplotlib, seaborn, scikit-learn, numpy, pillow
Install with: pip install tensorflow matplotlib seaborn scikit-learn numpy pillow

"""

from __future__ import annotations
import os
import sys
import json
import argparse
import pickle
from pathlib import Path

try:
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
except Exception as e:
    print("Missing plotting/scikit-learn dependencies. Install: matplotlib seaborn scikit-learn numpy")
    raise

# Keras / TF imports can fail if TensorFlow not installed; handle gracefully
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except Exception:
    try:
        from keras.models import load_model
        from keras.preprocessing.image import ImageDataGenerator
    except Exception:
        load_model = None
        ImageDataGenerator = None


def ensure_output_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def load_history(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"History file not found: {path}")
    if path.suffix.lower() in ('.json',):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    elif path.suffix.lower() in ('.pkl', '.pickle'):
        with open(path, 'rb') as f:
            return pickle.load(f)
    else:
        # try JSON first then pickle
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            with open(path, 'rb') as f:
                return pickle.load(f)


def plot_history(history: dict, out_dir: Path, filename_prefix: str = 'history'):
    # Normalize keys
    keys = set(history.keys())
    # common names
    acc_key = 'accuracy' if 'accuracy' in keys else ('acc' if 'acc' in keys else None)
    val_acc_key = 'val_accuracy' if 'val_accuracy' in keys else ('val_acc' if 'val_acc' in keys else None)
    loss_key = 'loss' if 'loss' in keys else None
    val_loss_key = 'val_loss' if 'val_loss' in keys else None

    epochs = None
    if loss_key is not None:
        epochs = range(1, len(history[loss_key]) + 1)
    elif acc_key is not None:
        epochs = range(1, len(history[acc_key]) + 1)
    else:
        raise ValueError('No loss or accuracy keys found in history')

    ensure_output_dir(out_dir)
    plt.style.use('seaborn')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    if loss_key is not None:
        axes[0].plot(epochs, history[loss_key], 'b-', label='training loss')
    if val_loss_key is not None:
        axes[0].plot(epochs, history[val_loss_key], 'r--', label='validation loss')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    # Accuracy
    if acc_key is not None:
        axes[1].plot(epochs, history[acc_key], 'b-', label='training acc')
    if val_acc_key is not None:
        axes[1].plot(epochs, history[val_acc_key], 'r--', label='validation acc')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()

    fig.tight_layout()
    out_path = out_dir / f"{filename_prefix}_metrics.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved history plot to: {out_path}")


def evaluate_model_and_plot(model_path: Path, test_dir: Path, img_size: int, batch_size: int, out_dir: Path):
    if load_model is None or ImageDataGenerator is None:
        raise RuntimeError('TensorFlow/Keras not available. Install tensorflow or keras to evaluate model.')

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    print('Loading model...')
    model = load_model(str(model_path))
    print('Preparing test data generator...')
    datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_gen = datagen.flow_from_directory(
        str(test_dir),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    # Run prediction-only evaluation to avoid mismatch errors between model and test generator classes
    print('Running predictions (prediction-only evaluation)...')
    preds = model.predict(test_gen, verbose=1)
    y_true = np.array(test_gen.classes)

    # Determine predicted labels
    if preds.ndim == 1 or (preds.ndim == 2 and preds.shape[1] == 1):
        y_pred = (preds.ravel() > 0.5).astype('int')
    else:
        y_pred = np.argmax(preds, axis=1)

    # Build mapping of test generator classes
    test_class_indices = test_gen.class_indices  # mapping name -> index
    test_index_to_name = {v: k for k, v in test_class_indices.items()}

    # Try to load known model classes from data/class_labels_plantvillage.json if present
    model_known_labels = None
    class_labels_path = Path('data') / 'class_labels_plantvillage.json'
    if class_labels_path.exists():
        try:
            with open(class_labels_path, 'r', encoding='utf-8') as f:
                j = json.load(f)
                model_known_labels = j.get('class_labels') or j.get('class_to_idx') and list(j.get('class_to_idx').keys())
        except Exception:
            model_known_labels = None

    # If model_known_labels is available, filter samples to only those classes
    if model_known_labels:
        model_label_set = set(model_known_labels)
        mask = [test_index_to_name[int(idx)] in model_label_set for idx in y_true]
        mask = np.array(mask, dtype=bool)
        if not mask.any():
            raise RuntimeError('No overlapping classes found between test set and model known labels.')
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]
        sample_names = [test_index_to_name[int(idx)] for idx in y_true_filtered]

        # Re-map labels to the model's label ordering for reporting (intersection order)
        labels_in_test = []
        for lbl in model_known_labels:
            if lbl in test_class_indices:
                labels_in_test.append(lbl)

        # Build human-readable label list
        labels = labels_in_test

    else:
        # No known model labels file: restrict to labels present in both by index equality up to min classes
        # Map index->name
        labels = [test_index_to_name[i] for i in range(len(test_index_to_name))]
        y_true_filtered = y_true
        y_pred_filtered = y_pred

    # Compute classification report only on filtered data
    report = classification_report(y_true_filtered, y_pred_filtered, target_names=labels, digits=4, zero_division=0)
    print('\nClassification Report (filtered):\n')
    print(report)

    # Save classification report
    ensure_output_dir(out_dir)
    report_path = out_dir / 'classification_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"Saved classification report to: {report_path}")

    # Confusion matrix on filtered labels
    cm = confusion_matrix(y_true_filtered, y_pred_filtered, labels=[test_class_indices[lbl] for lbl in labels])
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix (filtered)')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    cm_path = out_dir / 'confusion_matrix.png'
    plt.savefig(cm_path, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to: {cm_path}")

    # Per-class precision/recall/f1
    precision, recall, f1, support = precision_recall_fscore_support(y_true_filtered, y_pred_filtered, labels=[test_class_indices[lbl] for lbl in labels], zero_division=0)
    x = np.arange(len(labels))
    width = 0.25
    plt.figure(figsize=(12, 6))
    plt.bar(x - width, precision, width, label='precision')
    plt.bar(x, recall, width, label='recall')
    plt.bar(x + width, f1, width, label='f1-score')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylabel('Score')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.title('Per-class metrics (filtered)')
    class_metrics_path = out_dir / 'per_class_metrics.png'
    plt.tight_layout()
    plt.savefig(class_metrics_path)
    plt.close()
    print(f"Saved per-class metrics plot to: {class_metrics_path}")


def parse_args(argv):
    p = argparse.ArgumentParser(description='Plot model metrics (history or evaluate model on test set)')
    p.add_argument('--history', type=str, help='Path to saved training history (JSON or pickle)')
    p.add_argument('--model', type=str, help='Path to saved Keras model (.h5)')
    p.add_argument('--test_dir', type=str, help='Path to test data directory (dir with subfolders per class)')
    p.add_argument('--img_size', type=int, default=224, help='Image size (square) for evaluation')
    p.add_argument('--batch_size', type=int, default=32, help='Batch size for evaluation/prediction')
    p.add_argument('--output_dir', type=str, default='outputs', help='Directory where plots/reports will be saved')
    p.add_argument('--show', action='store_true', help='Show plots interactively (also saves)')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    out_dir = Path(args.output_dir)

    if args.history:
        hist_path = Path(args.history)
        history = load_history(hist_path)
        # If history was saved as Keras History object in a dict under 'history' key
        if isinstance(history, dict) and 'history' in history and isinstance(history['history'], dict):
            history = history['history']
        plot_history(history, out_dir)
        if args.show:
            print('Plots saved. Use --show only to view interactively; this script currently saves to disk by default.')
        return

    if args.model and args.test_dir:
        model_path = Path(args.model)
        test_dir = Path(args.test_dir)
        evaluate_model_and_plot(model_path, test_dir, args.img_size, args.batch_size, out_dir)
        if args.show:
            print('Saved evaluation plots. To view them interactively run a Python REPL or open the PNGs.')
        return

    print('No valid operation specified. Provide --history or both --model and --test_dir.')


if __name__ == '__main__':
    main()
