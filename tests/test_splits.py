
from pathlib import Path

import numpy as np
import yaml


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_dataset(filename):
    """Load a processed ECG dataset."""

    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}. "
            "Run src/data/preprocess.py first."
        )

    with np.load(file_path) as data:
        X = data["X"]
        y = data["y"]
        record_ids = data["record_ids"]

    return X, y, record_ids


def test_train_test_records_are_disjoint():
    """Train records must not overlap with Test records."""

    _, _, train_ids = load_dataset("train.npz")
    _, _, test_ids = load_dataset("test.npz")

    assert set(train_ids).isdisjoint(set(test_ids))


def test_validation_test_records_are_disjoint():
    """Validation records must not overlap with Test records."""

    _, _, val_ids = load_dataset("val.npz")
    _, _, test_ids = load_dataset("test.npz")

    assert set(val_ids).isdisjoint(set(test_ids))


def test_train_validation_records_are_disjoint():
    """Train records must not overlap with Validation records."""

    _, _, train_ids = load_dataset("train.npz")
    _, _, val_ids = load_dataset("val.npz")

    assert set(train_ids).isdisjoint(set(val_ids))


def test_record_ids_match_configured_splits():
    """Saved record IDs must belong to their configured split."""

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    _, _, train_ids = load_dataset("train.npz")
    _, _, val_ids = load_dataset("val.npz")
    _, _, test_ids = load_dataset("test.npz")

    ds1_records = set(config["ds1_records"])
    ds2_records = set(config["ds2_records"])

    train_records = set(train_ids.tolist())
    val_records = set(val_ids.tolist())
    test_records = set(test_ids.tolist())

    assert train_records.issubset(ds1_records)
    assert val_records.issubset(ds1_records)
    assert test_records.issubset(ds2_records)



