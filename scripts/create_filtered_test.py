"""
Create a filtered test directory containing only the class folders listed in
data/class_labels_plantvillage.json (or class_to_idx keys).

Usage (from project root):
    python scripts/create_filtered_test.py --src data/plantvillage_test --dst data/test_filtered_for_model

The script copies files (not metadata) and preserves subfolder structure for selected classes.
It prints a summary of copied classes and counts.
"""
from pathlib import Path
import shutil
import json
import argparse


def load_model_labels(path: Path):
    if not path.exists():
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            j = json.load(f)
            if 'class_labels' in j and isinstance(j['class_labels'], list):
                return j['class_labels']
            if 'class_to_idx' in j and isinstance(j['class_to_idx'], dict):
                return list(j['class_to_idx'].keys())
    except Exception:
        return None
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', type=str, default='data/plantvillage_test')
    p.add_argument('--dst', type=str, default='data/test_filtered_for_model')
    args = p.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    class_labels_path = Path('data') / 'class_labels_plantvillage.json'
    model_labels = load_model_labels(class_labels_path)
    if not model_labels:
        print('Could not find model class labels file at', class_labels_path)
        print('Exiting.')
        return

    copied = {}
    for lbl in model_labels:
        src_dir = src / lbl
        if src_dir.exists() and src_dir.is_dir():
            dst_dir = dst / lbl
            dst_dir.mkdir(parents=True, exist_ok=True)
            count = 0
            for item in src_dir.iterdir():
                if item.is_file():
                    try:
                        shutil.copy2(item, dst_dir / item.name)
                        count += 1
                    except Exception as e:
                        print(f'Error copying {item}: {e}')
            copied[lbl] = count
        else:
            copied[lbl] = 0

    total_files = sum(copied.values())
    total_classes_with_files = sum(1 for v in copied.values() if v > 0)

    print('Filtered test directory created at:', dst)
    print('Total classes in model label list:', len(model_labels))
    print('Classes with images copied:', total_classes_with_files)
    print('Total files copied:', total_files)
    print('\nPer-class counts:')
    for k, v in copied.items():
        print(f'  {k}: {v}')

if __name__ == '__main__':
    main()
