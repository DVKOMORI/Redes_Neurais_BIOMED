import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import seaborn as sb

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

import cv2

import skimage
import skimage.exposure
import skimage.transform
import scipy.signal
import scipy

# Abrir Imagem
img = cv2.imread('ImagemFuzzyCluster01B.pgm', 0)
img = skimage.img_as_float(img)

(M, N) = np.shape(img)

# Construção da função de pertinência

roi = cv2.selectROI(img)

cv2.destroyAllWindows()
cmin = roi[0]
lmin = roi[1]
cmax = roi[0] + roi[2]
lmax = roi[1] + roi[3]

seed_lin = int(lmin + np.round(roi[3] / 2))
seed_col = int(cmin + np.round(roi[2] / 2))

# Pertinência à distância

mediaIntROI = np.mean(img[lmin:lmax, cmin:cmax])
desvioIntROI = np.std(img[lmin:lmax, cmin:cmax])

x_values = np.arange(0, 1, 0.01)

# Gaussiana: exp(-0.5 * ((x - μ) / σ)^2)
funcPertinenciaIntern = np.exp(-0.5 * ((x_values - mediaIntROI) / desvioIntROI) ** 2)

plt.figure()
plt.title('Pertinencia a Intensidade')
plt.plot(x_values, funcPertinenciaIntern)
plt.xlabel('Intensidade')
plt.ylabel('Pertinência')
plt.axvline(mediaIntROI, color='r', linestyle='--', label=f'μ={mediaIntROI:.3f}')
plt.legend()

# Pertinencia à Distância 
mediaDistROI = np.sqrt((200 - seed_lin)**2 + (200 - seed_col)**2)
desvioDistROI = (np.min([roi[2], roi[3]]))

x_values = np.arange(0, 200, 1)

funcPertinenciaDist = np.exp(-0.5 * ((x_values - mediaDistROI) / desvioDistROI) ** 2)

plt.figure()
plt.title('Pertinencia a distância')
plt.xlabel('Distância')
plt.ylabel('Pertinencia ')
plt.axvline(mediaDistROI, color='r', linestyle='--', label=f'm-{mediaDistROI:.3f}')
plt.plot(x_values, funcPertinenciaDist)

# Construção da matriz de atributos
img_PertinenciaIntern = np.zeros((M,N), dtype = float)
img_PertinenciaDist = np.zeros((M,N), dtype = float)

for l in range(M):
    for c in range(N):
        img_PertinenciaIntern [l, c] = np.exp(-0.5*(((img[l,c] - mediaIntROI) / desvioIntROI) ** 2))

        distc = c - (N/2)
        distl = l - (M/2)
        dist = np.sqrt(distc**2 + distl**2)
        img_PertinenciaDist[l,c] = np.exp(-0.5*(((dist - mediaDistROI)/desvioDistROI)**2))

plt.figure()
plt.title('img_PertinenciaIntern')
plt.imshow(img_PertinenciaIntern,cmap='gray')

plt.figure()
plt.title('img_PertinenciaDist')
plt.imshow(img_PertinenciaDist, cmap='gray')

# Conversão para vetor de Atributos

at1_Int = img_PertinenciaIntern.flatten()
at2_Dist = img_PertinenciaDist.flatten()

# Construção do DataFrame

X_df = np.column_stack((at1_Int, at2_Dist))

df_raw = pd.DataFrame({"x": X_df[:, 0].astype(float), "y": X_df[:, 1].astype(float)})

# plot1
sb.pairplot(df_raw)

# np 2 pd.dataframe

X_df_raw = df_raw.to_numpy()

kmeans = KMeans(n_clusters=4, random_state=0)
kmeans.fit(X_df_raw)
kmeans.labels_

df_raw['K-classes'] = kmeans.labels_

sb.pairplot(df_raw, hue='K-classes')

# Fazer a seleção de uma classe especifica

df_SelectAll = df_raw.iloc[:,[0,1,2]]
print(df_SelectAll)

df_Classes = df_raw.iloc[:, [2]]
print(df_Classes)

X_df_Classes = df_Classes.to_numpy()
matrixClasses = X_df_Classes.reshape(M, N)  

matrixClassesXbin = matrixClasses == 3

plt.figure()
plt.title('matrixClassesXbin')
plt.imshow(matrixClassesXbin, cmap='gray')

# Pixels das regiões das classes desejadas
imFinal = img * matrixClassesXbin
plt.figure()
plt.title('imFinal')
plt.imshow(imFinal, cmap = 'gray')

plt.show()