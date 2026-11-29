import seaborn as sb
import numpy as np
import pandas as pd

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Carregar e organizar dados

df = pd.read_csv('Painted_Data_MLP03.csv')

X_df = df.to_numpy()

df_raw = pd.DataFrame({"x": X_df[2:, 0].astype(float), "y": X_df[2:, 1].astype(float)})
sb.pairplot(df_raw)

df_target = pd.DataFrame({"x": X_df[2:, 0].astype(float), "y": X_df[2:, 1].astype(float), "target": X_df[2:, 2].astype(float)})
sb.pairplot(df_target, hue="target")

# pd para dataframe

X_df_raw = df_raw.to_numpy()
X_df_target = df_target.to_numpy()

# Separar atributos e targets
X = X_df_raw
y = X_df_target[:, 2]

# Split para treinamento
test_size = 0.3 
random_state = 0

X_train, X_test, y_train, y_test, = train_test_split(X, y, test_size=test_size, random_state=random_state)

sb.pairplot(pd.DataFrame(X_train))
sb.pairplot(pd.DataFrame(X_test))

# Criar Perceptron
ppn = Perceptron(penalty=None, eta0 = 0.05, random_state=random_state, n_iter_no_change=100)

# Treinar
ppn.fit(X_train, y_train)

# Predictions:
y_pred = ppn.predict(X_test) 

# Imprimir resultados
print(f"accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# Plotar Gold Standart
df_test = pd.DataFrame({"x": X_test[:, 0].astype(float), "y": X_test[:, 1].astype(float), "target": y_test.astype(float)})
sb.pairplot(df_test, hue = "target")

# Plotar predictions
df_pred = pd.DataFrame ({"x": X_test[:, 0].astype(float), "y": X_test[:, 1].astype(float), "target": y_pred.astype(float)})
sb.pairplot(df_pred, hue = "target")

plt.show()