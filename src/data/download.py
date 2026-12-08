
from pathlib import Path
import wfdb


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset download directory
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_mitbih():
    """Download the MIT-BIH Arrhythmia Database."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting MIT-BIH database download...")

    wfdb.dl_database(
        "mitdb",
        str(RAW_DATA_DIR)
    )

    print(f"Download completed: {RAW_DATA_DIR}")


if __name__ == "__main__":
    download_mitbih()


