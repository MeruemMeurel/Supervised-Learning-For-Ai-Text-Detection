import json
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB

from src.data.utils import load_jsonl,extract_texts_and_labels

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "raw"

TRAIN_FILE = DATA_DIR / "subtaskA_train_monolingual.jsonl"
DEV_FILE = DATA_DIR / "subtaskA_dev_monolingual.jsonl"

def main():
    train_records = load_jsonl(TRAIN_FILE)
    dev_records = load_jsonl(DEV_FILE)

    x_train, y_train = extract_texts_and_labels(train_records)
    x_dev, y_dev = extract_texts_and_labels(dev_records)

    vectorizer = CountVectorizer()
    x_train = vectorizer.fit_transform(x_train)
    x_dev = vectorizer.transform(x_dev)

    model = MultinomialNB()
    model.fit(x_train, y_train)

    y_pred = model.predict(x_dev)

    accuracy = accuracy_score(y_dev, y_pred)

    print("Experiment: Naive Bayes + CountVectorizer")
    print(f"Numero esempi train: {x_train.shape[0]}")
    print(f"Numero esempi dev: {x_dev.shape[0]}")
    print(f"Numero feature: {x_train.shape[1]}")
    print(f"Accuracy sul dev set: {accuracy:.4f}")

if __name__ == "__main__":
    main()