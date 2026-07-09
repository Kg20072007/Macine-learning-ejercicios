import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("student_classification_dataset.csv")

X = data[["horas","asistencia","nota"]]
y = data["aprueba"]

modelo = DecisionTreeClassifier()

modelo.fit(X,y)

print(modelo.predict([[4,80,3.8]]))