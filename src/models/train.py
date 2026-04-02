from sklearn.naive_bayes import MultinomialNB

def train_multinomial_naive_bayes(x_train, y_train):
    model = MultinomialNB()
    model.fit(x_train, y_train)
    return model