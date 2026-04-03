from src.config.paths import TRAIN_FILE, DEV_FILE
from src.data.utils import load_jsonl,extract_texts_and_labels
from src.models.train import train_multinomial_naive_bayes
from src.evaluation.metrics import compute_accuracy
from src.features.vectorizers import build_char_tfidf_vectorizer

def main():
    print("Loading data...")
    train_set = load_jsonl(TRAIN_FILE)
    dev_set = load_jsonl(DEV_FILE)
    print("Loaded datasets")

    x_train, y_train = extract_texts_and_labels(train_set)
    x_dev, y_dev = extract_texts_and_labels(dev_set)

    print("Extracted texts and labels")
    print("Building vectorizer...")

    vectorizer = build_char_tfidf_vectorizer()
    print("Transforming datasets...")
    x_train_vector = vectorizer.fit_transform(x_train)
    x_dev_vector = vectorizer.transform(x_dev)
    print("Datasets tranformed")

    print("Training model...")
    model = train_multinomial_naive_bayes(x_train_vector, y_train)
    print("Predicting results...")
    y_pred = model.predict(x_dev_vector)
    print("Evaluating accuracy...")
    accuracy = compute_accuracy(y_dev, y_pred)

    print("-" * 80)
    print("Experiment: Naive Bayes with char TF-IDF")
    print("-" * 80)
    print(f"Train set size: {x_train_vector.shape[0]}")
    print(f"Dev set size: {x_dev_vector.shape[0]}")
    print(f"Number of features: {x_train_vector.shape[1]}")
    print(f"Accuracy on the dev set: {accuracy:.4f}")

if __name__ == "__main__":
    main()
