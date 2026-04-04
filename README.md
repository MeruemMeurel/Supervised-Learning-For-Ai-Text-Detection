# Rilevamento di testo generato da LLM

Progetto finale per il corso di **Intelligenza Artificiale**.

Il progetto riguarda la classificazione di testo generato da LLM, sulla base degli esperimenti di **Urlana et al. (2024)** sul **Subtask A monolingual** del **SemEval-2024 Task 8**.
Sono stati utilizzati i modelli **Naive Bayes** e **Perceptron**, sostituendo la **Logistic Regression** presente in **Urlana et al. (2024)** con **Perceptron**.

## Obiettivo

Classificare un testo come:

- `0` = human-written
- `1` = machine-generated

Sono stati eseguiti 8 esperimenti, combinando:

- **2 modelli**: Naive Bayes, Perceptron
- **4 rappresentazioni del testo**:
  - Count Vectorizer
  - Word TF-IDF
  - Word n-gram TF-IDF
  - Character TF-IDF

## Struttura del progetto

- `src/config/paths.py`  
  Definisce i percorsi delle directory e file principali del progetto.

- `src/data/utils.py`  
  Contiene le funzioni per leggere i file JSONL ed estrarre testi e *labels*.

- `src/data/inspect_data.py`  
  Script opzionale per una rapida ispezione del dataset.

- `src/features/vectorizers.py`  
  Definisce i vettorizzatori usati negli esperimenti:
  - Count Vectorizer
  - Word TF-IDF
  - Word n-gram TF-IDF
  - Character TF-IDF

- `src/models/train.py`  
  Contiene le funzioni di addestramento dei modelli:
  - `train_multinomial_naive_bayes(...)`
  - `train_perceptron(...)`

- `src/evaluation/metrics.py`  
  Contiene la funzione per il calcolo dell'accuracy.

- `src/experiments/naive_bayes/`  
  Contiene i 4 esperimenti con Naive Bayes.

- `src/experiments/perceptron/`  
  Contiene i 4 esperimenti con Perceptron.

- `src/visualization/`  
  Contiene gli script per generare i grafici finali.

- `report/`  
  Contiene la relazione finale (`relazione.tex`, `relazione.pdf`) e le immagini usate nella relazione.

## Requisiti

Installare le dipendenze dalla root del progetto:

```bash
pip install -r requirements.txt
```

## Dataset
Contenuto in 
- `data/raw`

Il progetto fa uso dei file ufficiali del **SemEval-2024 Task 8 - Subtask A Monolingual** 
- `subtaskA_train_monolingual.jsonl`
- `subtaskA_dev_monolingual.jsonl`

**NB**: il dataset non sarà caricato nel repository del progetto, ma è disponibile al [link ufficiale Google Drive](https://drive.google.com/drive/folders/1CAbb3DjrOPBNm0ozVBfhvrEh9P9rAppc)

## Come eseguire gli esperimenti
I seguenti comandi permettono l'esecuzione degli script usati per ottenere i risultati riportati nella relazione.

Tutti i comandi vanno lanciati dalla **root del progetto**

### Ispezione del dataset
```bash
python -m src.data.inspect_data
```
### Esperimenti con Naive Bayes
```bash
python -m src.experiments.naive_bayes.experiment_nb_count
python -m src.experiments.naive_bayes.experiment_nb_tfidf_word
python -m src.experiments.naive_bayes.experiment_nb_tfidf_ngram
python -m src.experiments.naive_bayes.experiment_nb_tfidf_char
```
### Esperimenti con Perceptron
```bash
python -m src.experiments.perceptron.experiment_perceptron_count
python -m src.experiments.perceptron.experiment_perceptron_tfidf_word
python -m src.experiments.perceptron.experiment_perceptron_tfidf_ngram
python -m src.experiments.perceptron.experiment_perceptron_tfidf_char
```
### Generazione dei grafici
#### Grafico Principale usato nella relazione
```bash
python -m src.visualization.plot_accuracy_vs_feature
```

#### Ulteriori grafici
```bash
python -m src.visualization.plot_accuracies
python -m src.visualization.plot_number_of_features
```

## Librerie utilizzate

Il progetto è stato sviluppato in **Python** utilizzando principalmente la libreria **scikit-learn** per:
- costruzione delle feature;
- addestramento dei modelli;
- valutazione dei risultati tramite accuracy.

Per la generazione dei grafici è stata utilizzata anche la libreria **matplotlib**.

### Relazione
La relazione finale si trova in 
- `report/relazione.pdf`

Il file sorgente LaTeX della relazione è anche esso disponibile in:
- `report/relazione.tex`
