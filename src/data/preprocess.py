
from pathlib import Path

import numpy as np
import wfdb
import yaml

from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split


# 1. Project paths and configuration

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def load_config():
    """Load project configuration."""

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)



# 2. AAMI annotation mapping
AAMI_MAPPING = {
    "N": 0,
    "L": 0,
    "R": 0,
    "e": 0,
    "j": 0,

    "A": 1,
    "a": 1,
    "J": 1,
    "S": 1,

    "V": 2,
    "E": 2,

    "F": 3,

    "/": 4,
    "f": 4,
    "Q": 4,
}

CLASS_NAMES = {
    0: "N",
    1: "S",
    2: "V",
    3: "F",
    4: "Q",
}


# 3. Bandpass filtering

def bandpass_filter(signal, config):
    """
    Apply a Butterworth bandpass filter.

    Removes:
    - Low-frequency baseline wander
    - High-frequency noise
    """

    sampling_rate = config["sampling_rate"]
    lowcut = config["lowcut"]
    highcut = config["highcut"]
    filter_order = config["filter_order"]

    nyquist_frequency = 0.5 * sampling_rate

    low = lowcut / nyquist_frequency
    high = highcut / nyquist_frequency

    b, a = butter(
        filter_order,
        [low, high],
        btype="bandpass"
    )

    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal


# 4. Per-beat normalization

def normalize_beat(beat):
    """Apply per-beat z-score normalization."""

    mean = np.mean(beat)
    std = np.std(beat)

    normalized = (beat - mean) / (std + 1e-8)

    return normalized.astype(np.float32)


# 5. Load and preprocess one ECG record

def process_record(record_id, config):
    """
    Load one record, find its MLII channel,
    filter the signal, and extract labeled beats.

    Returns:
        beats: ECG windows
        labels: AAMI class labels
        record_ids: Record ID for every beat
    """

    record_path = RAW_DATA_DIR / record_id

    print(f"\nProcessing record {record_id}...")

    # Load ECG recording
    record = wfdb.rdrecord(str(record_path))

    # Find the MLII channel
    channel_names = [
        name.strip().upper()
        for name in record.sig_name
    ]
    print("channel names : ", channel_names)

    if "MLII" not in channel_names:
        print(
            f"WARNING: Record {record_id} has no MLII channel. "
            "Skipping this record."
        )
        return [], [], []

    channel_index = channel_names.index("MLII")

    signal = record.p_signal[:, channel_index]

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            f"Record {record_id} contains non-finite signal values."
        )

    # Apply bandpass filter
    filtered_signal = bandpass_filter(signal, config)

    # Load beat annotations
    annotations = wfdb.rdann(
        str(record_path),
        extension="atr"
    )

    samples_before = config["samples_before"]
    samples_after = config["samples_after"]

    beats = []
    labels = []
    record_ids = []

    # Process each annotation
    for sample, symbol in zip(
        annotations.sample,
        annotations.symbol
    ):

        # Ignore annotations outside the AAMI mapping
        if symbol not in AAMI_MAPPING:
            continue

        start = sample - samples_before
        end = sample + samples_after

        # Skip beats near signal boundaries
        if start < 0 or end > len(filtered_signal):
            continue

        # Extract 360-sample heartbeat
        beat = filtered_signal[start:end]

        # Ensure expected window length
        if len(beat) != config["window_size"]:
            continue

        # Normalize individual heartbeat
        beat = normalize_beat(beat)

        beats.append(beat)
        labels.append(AAMI_MAPPING[symbol])
        record_ids.append(record_id)

    print(
        f"Record {record_id}: "
        f"{len(beats)} labeled beats extracted"
    )

    return beats, labels, record_ids


# 6. Process multiple records

def process_records(record_list, config):
    """Process a list of ECG records."""

    all_beats = []
    all_labels = []
    all_record_ids = []

    processed_records = []

    for record_id in record_list:

        beats, labels, record_ids = process_record(
            record_id,
            config
        )

        if len(beats) == 0:
            continue

        all_beats.extend(beats)
        all_labels.extend(labels)
        all_record_ids.extend(record_ids)

        processed_records.append(record_id)

    if not all_beats:
        raise RuntimeError(
            "No valid heartbeat samples were extracted."
        )

    X = np.asarray(all_beats, dtype=np.float32)
    y = np.asarray(all_labels, dtype=np.int64)
    record_ids = np.asarray(all_record_ids)

    return X, y, record_ids, processed_records


# 7. Save processed dataset
def save_dataset(filename, X, y, record_ids):
    """Save ECG samples, labels, and record IDs."""

    output_path = PROCESSED_DATA_DIR / filename

    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        record_ids=record_ids
    )

    print(f"\nSaved: {output_path}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Record IDs shape: {record_ids.shape}")


# 8. Display class distribution

def print_class_counts(split_name, labels):
    """Print the number of samples in each AAMI class."""

    print(f"\n{split_name} class distribution:")

    counts = np.bincount(labels, minlength=5)

    for class_id, count in enumerate(counts):
        class_name = CLASS_NAMES[class_id]

        print(f"{class_name}: {count}")


# 9. Main preprocessing pipeline

def main():

    config = load_config()

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ds1_records = config["ds1_records"]
    ds2_records = config["ds2_records"]

    # Verify the configured record lists
    if set(ds1_records) & set(ds2_records):
        raise ValueError(
            "DS1 and DS2 contain overlapping record IDs."
        )

    print("`````````````````````````````````")
    print("ECG PREPROCESSING STARTED")
    print("`````````````````````````````````")

    # Split DS1 records into Train and Validation
    train_records, val_records = train_test_split(
        ds1_records,
        test_size=config["validation_size"],
        random_state=config["seed"],
        shuffle=True
    )

    print("\nRecord-level split:")
    print("Train records:", sorted(train_records))
    print("Validation records:", sorted(val_records))
    print("Test records:", sorted(ds2_records))

    # Process Train records
    X_train, y_train, ids_train, processed_train = (
        process_records(train_records, config)
    )

    # Process Validation records
    X_val, y_val, ids_val, processed_val = (
        process_records(val_records, config)
    )

    # Process held-out Test records
    X_test, y_test, ids_test, processed_test = (
        process_records(ds2_records, config)
    )

    # Verify record-level separation
    train_ids = set(ids_train.tolist())
    val_ids = set(ids_val.tolist())
    test_ids = set(ids_test.tolist())

    assert train_ids.isdisjoint(val_ids), (
        "Train and Validation records overlap!"
    )

    assert train_ids.isdisjoint(test_ids), (
        "Train and Test records overlap!"
    )

    assert val_ids.isdisjoint(test_ids), (
        "Validation and Test records overlap!"
    )

    # Save datasets
    save_dataset(
        "train.npz",
        X_train,
        y_train,
        ids_train
    )

    save_dataset(
        "val.npz",
        X_val,
        y_val,
        ids_val
    )

    save_dataset(
        "test.npz",
        X_test,
        y_test,
        ids_test
    )

    # Print class distributions
    print_class_counts("TRAIN", y_train)
    print_class_counts("VALIDATION", y_val)
    print_class_counts("TEST", y_test)

    # Report records that were skipped
    print("\nSuccessfully processed records:")
    print("Train:", sorted(processed_train))
    print("Validation:", sorted(processed_val))
    print("Test:", sorted(processed_test))

    print("\n`````````````````````````````````")
    print("PREPROCESSING COMPLETED")
    print("Patient-disjoint assertions passed.")
    print("```````````````````````````````````")


if __name__ == "__main__":
    main()
