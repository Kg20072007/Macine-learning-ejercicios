import pandas as pd
from sklearn.cluster import KMeans

data = pd.read_csv("customer_clustering_dataset.csv")

modelo = KMeans(n_clusters=2)

modelo.fit(data)

print(modelo.labels_)