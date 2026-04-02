import json
from pathlib import Path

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

def extract_texts_and_labels(records):
    texts = []
    labels = []
    for record in records:
        text = record.get("text", "")
        label = record.get("label", "")

        if not isinstance(text, str):
            text = str(text)

        texts.append(text)
        labels.append(label)

    return texts, labels