import os
from re import A
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd 
from sklearn.cluster import KMeans
import seaborn as sb

import cv2
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

import skimage
import skimage.exposure
import skimage.transform
import scipy.signal
import scipy

# Abrir Imagem   
img = cv2.imread('ImagemFuzzyCluster02.pgm', 0)
img = skimage.img_as_float(img)

(M,N) = np.shape(img)

plt.figure()
plt.title('img_original')
plt.imshow(img, cmap='gray')
# plt.show()

# Converter para vetor

atr_intensidade = img.flatten()

# Conversão para dataframe
X_df = np.column_stack((atr_intensidade, atr_intensidade))
df_raw = pd.DataFrame({"x": X_df[:, 0].astype(float), "y": X_df[:, 1].astype(float)})
sb.pairplot(df_raw)

# Usando o K-means
X_df_raw = df_raw.to_numpy()

kmeans = KMeans(n_clusters=4, random_state=0)
kmeans.fit(X_df_raw)
kmeans.labels_

df_raw['K-classes'] = kmeans.labels_

sb.pairplot(df_raw, hue='K-classes')

# Selecionando a imagem

df_SelectAll = df_raw.iloc[:,[0,1,2]]
print(df_SelectAll)

df_Classes = df_raw.iloc[:, [2]]
print(df_Classes)

X_df_Classes = df_Classes.to_numpy()
matrixClasses = X_df_Classes.reshape(M, N)  

# Binariza classe desejada
matrixClassesXbin = matrixClasses == 1

plt.figure()
plt.title('matrixClassesXbin')
plt.imshow(matrixClassesXbin, cmap='gray')

# Pixels das regiões das classes desejadas
imFinal = img * matrixClassesXbin
plt.figure()
plt.title('imFinal')
plt.imshow(imFinal, cmap = 'gray')

plt.show()