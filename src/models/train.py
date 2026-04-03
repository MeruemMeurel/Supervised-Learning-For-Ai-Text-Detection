from sklearn.linear_model import Perceptron
from sklearn.naive_bayes import MultinomialNB

def train_multinomial_naive_bayes(x_train, y_train):
    model = MultinomialNB()
    model.fit(x_train, y_train)
    return model

def train_perceptron(x_train, y_train):
    model = Perceptron(random_state=42)
    model.fit(x_train, y_train)
    return model