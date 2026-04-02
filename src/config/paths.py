from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT_DIR / "results"
REPORT_DIR = ROOT_DIR / "report"

TRAIN_FILE = RAW_DATA_DIR / "subtaskA_train_monolingual.jsonl"
DEV_FILE = RAW_DATA_DIR / "subtaskA_dev_monolingual.jsonl"