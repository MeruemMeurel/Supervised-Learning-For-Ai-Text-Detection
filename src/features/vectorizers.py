from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer

def build_count_vectorizer():
    return CountVectorizer()

def build_word_tfidf_vectorizer():
    return TfidfVectorizer()

def build_ngram_tfidf_vectorizer():
    return TfidfVectorizer(analyzer='word',ngram_range=(2,3))

def build_char_tfidf_vectorizer():
    return TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3)
