from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer

def build_count_vectorizer():
    return CountVectorizer()

def build_word_tfidf_vectorizer():
    return TfidfVectorizer()

def builf_ngram_tfidf_vectorizer():
    return TfidfVectorizer(analyzer='word')

def build_char_tfidf_vectorizer():
    return TfidfVectorizer(analyzer='char')
