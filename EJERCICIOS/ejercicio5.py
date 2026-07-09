import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import MultinomialNB

data = pd.read_csv("chatbot_intents_dataset.csv")

X = data["pregunta"]
y = data["categoria"]

vector = CountVectorizer()

X_vector = vector.fit_transform(X)

modelo = MultinomialNB()

modelo.fit(X_vector,y)

while True:

    texto = input("Tú: ")

    if texto=="salir":
        break

    pred = modelo.predict(vector.transform([texto]))

    print(pred[0])