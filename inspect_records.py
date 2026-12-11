
import numpy as np
from collections import Counter

CLASS_NAMES = {
    0: "N",
    1: "S",
    2: "V",
    3: "F",
    4: "Q",
}

for split in ["train", "val"]:

    data = np.load(f"data/processed/{split}.npz")

    labels = data["y"]
    record_ids = data["record_ids"]

    print(f"\n{'=' * 55}")
    print(f"{split.upper()} RECORD-WISE CLASS DISTRIBUTION")
    print("=" * 55)

    for record in np.unique(record_ids):

        mask = record_ids == record
        counts = Counter(labels[mask])

        distribution = {
            CLASS_NAMES[class_id]: counts.get(class_id, 0)
            for class_id in range(5)
        }

        print(f"Record {record}: {distribution}")
