import os
from this import d
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sb
from sklearn.cluster import KMeans

import cv2
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

import skimage
import skimage.exposure
import skimage.transform
import scipy.signal
import scipy

# df = pd.read_csv('Painted_Data01.csv')
df = pd.read_csv('Painted_Data02.csv')
# df = pd.read_csv('Painted_Data03.csv')

X_df = df.to_numpy()

df_raw = pd.DataFrame({"X": X_df[2:, 0].astype(float), "y": X_df[2:, 1].astype(float)})

sb.pairplot(df_raw)


df_target = pd.DataFrame({"X": X_df[2: ,0].astype(float), "y": X_df[2: ,1].astype(float), "target":  X_df[2: ,2].astype(str)})

sb.pairplot(df_target, hue="target")
X_df_raw = df_raw.to_numpy()
X_df_target = df_target.to_numpy()

kmeans = KMeans(n_clusters = 5, random_state=0)
kmeans.fit(X_df_raw)
kmeans.labels_

df_raw['K-classes'] = kmeans.labels_

sb.pairplot(df_raw, hue='K-classes')
sb.pairplot(df_target, hue='target')

#############################################################################################

df_SelectAll = df_raw.iloc[:, [0, 1, 2]]
print(df_SelectAll)

df_Select_0 = df_SelectAll[df_SelectAll["K-classes"] == 0]
sb.pairplot(df_Select_0, hue = 'K-classes')  

df_Select_1 = df_SelectAll[df_SelectAll["K-classes"] == 1]
sb.pairplot(df_Select_1, hue = 'K-classes')  

df_Select_2 = df_SelectAll[df_SelectAll["K-classes"] == 2]
sb.pairplot(df_Select_2, hue = 'K-classes')  

df_Select_3 = df_SelectAll[df_SelectAll["K-classes"] == 3]
sb.pairplot(df_Select_3, hue = 'K-classes')  

df_Select_4 = df_SelectAll[df_SelectAll["K-classes"] == 4]
sb.pairplot(df_Select_4, hue = 'K-classes')  

plt.show()