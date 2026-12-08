"""Load generated PNGs from every style and make a 90/10 split."""

from pathlib import Path
import random

import numpy as np
from PIL import Image


def load_data(data_dir="data/generated", test_fraction=0.1, seed=42, image_size=128):
    """Return ((x_train, y_train), (x_test, y_test), class_names).

    Expects data_dir/style/class_name/*.png, as written by generate_dataset.py.
    Styles are combined; each style/class folder is shuffled and split separately.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")

    style_class_dirs = sorted(
        (class_dir for style_dir in root.iterdir() if style_dir.is_dir()
         for class_dir in style_dir.iterdir() if class_dir.is_dir()),
        key=lambda path: (path.parent.name, path.name),
    )
    class_names = sorted({path.name for path in style_class_dirs})
    if not class_names:
        raise ValueError(f"No generated style/class folders found in {root}")
    label_for = {name: index for index, name in enumerate(class_names)}

    rng = random.Random(seed)
    train_paths, test_paths = [], []
    y_train, y_test = [], []
    for folder in style_class_dirs:
        files = sorted(path for path in folder.glob("*.png") if path.is_file())
        if len(files) < 2:
            raise ValueError(f"Need at least 2 PNGs in {folder}")
        rng.shuffle(files)
        test_count = max(1, round(len(files) * test_fraction))
        test_count = min(test_count, len(files) - 1)
        label = label_for[folder.name]
        test_paths.extend(files[:test_count])
        train_paths.extend(files[test_count:])
        y_test.extend([label] * test_count)
        y_train.extend([label] * (len(files) - test_count))

    train_pairs = list(zip(train_paths, y_train))
    rng.shuffle(train_pairs)
    train_paths, y_train = map(list, zip(*train_pairs))

    def read_png(path):
        with Image.open(path) as image:
            image = image.convert("L").resize((image_size, image_size), Image.Resampling.LANCZOS)
            return np.asarray(image, dtype=np.float32) / 255.0

    x_train = np.stack([read_png(path) for path in train_paths])[..., np.newaxis]
    x_test = np.stack([read_png(path) for path in test_paths])[..., np.newaxis]
    return (x_train, np.asarray(y_train)), (x_test, np.asarray(y_test)), class_names
