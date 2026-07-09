import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("housing_regression_dataset.csv")

X = data[["metros","habitaciones","edad"]]
y = data["precio"]

modelo = LinearRegression()
modelo.fit(X,y)

prediccion = modelo.predict([[150,4,10]])

print("Precio:", prediccion)