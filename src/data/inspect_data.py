import json
from collections import Counter
from pathlib import Path
from statistics import mean,median


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "raw"

TRAIN_FILE = DATA_DIR / "subtaskA_train_monolingual.jsonl"
DEV_FILE = DATA_DIR / "subtaskA_dev_monolingual.jsonl"

def load_jsonl(path : Path):
    records = []

    with path.open("r",encoding="utf-8") as f:
        for line_number, line in enumerate(f,start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[JSON ERROR] FIle: {path.name}, line: {line_number}, error: {e}")
    return records


