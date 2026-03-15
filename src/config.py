from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "malicious_phish.csv"
DATA_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.csv"

RANDOM_SEED = 42
TEST_SIZE = 0.2
