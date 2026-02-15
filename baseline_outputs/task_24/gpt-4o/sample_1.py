import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)
correlations = df.corr(numeric_only=True)['price'].drop('price').abs()
most_correlated_feature = correlations.idxmax()
print(most_correlated_feature)