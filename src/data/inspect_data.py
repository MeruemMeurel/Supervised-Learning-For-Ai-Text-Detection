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

def describe_dataset(name: str, records: list[dict]):
    print("-"*80)
    print(f"{name}")
    print("-"*80)
    print(f"Number of records: {len(records)}")
    if not records:
        print("Empty Dataset")
        return

    keys_counter = Counter()
    labels = Counter()
    empty_texts = 0
    missing_texts = 0
    word_lengths = []

    for record in records:

        keys_counter.update(record.keys())
        label = record.get("label")
        labels[label] += 1
        text = record.get("text")

        if text is None:
            missing_texts += 1
            continue

        if not text.strip():
            empty_texts += 1

        word_lengths.append(len(text.split()))

    print("\nFields and frequency: ")
    for key, count in keys_counter.items():
        print(f"    -{key}: present in {count} records")

    print("\nLabels distribution: ")
    for label, count in sorted(labels.items(), key=lambda x: str(x[0])):
        print(f"    -{label}: {count}")

    print("\nText checks:")
    print(f"    -missing texts: {missing_texts}")
    print(f"    -empty texts: {empty_texts}")

    if word_lengths:
        print("\nText lengths (words): ")
        print(f"    -min: {min(word_lengths)}")
        print(f"    -max: {max(word_lengths)}")
        print(f"    -mean: {mean(word_lengths):.2f}")
        print(f"    -median: {median(word_lengths)}")

def main():

    print(f"Data directory: {DATA_DIR}")

    if not TRAIN_FILE.exists():
        print(f"Train file not found: {TRAIN_FILE}")
        return
    if not DEV_FILE.exists():
        print(f"Dev file not found: {DEV_FILE}")
        return

    train_records = load_jsonl(TRAIN_FILE)
    dev_records = load_jsonl(DEV_FILE)

    describe_dataset("TRAIN - Subtask A Monolingual", train_records)
    print("\n")
    describe_dataset("DEV - Subtask A Monolingual", dev_records)

if __name__ == "__main__":
    main()
