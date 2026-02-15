import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.columns:
    if df[column].dtype in [np.int64, np.float64]:
        if df[column].mean() == int(df[column].mean()):
            df[column].fillna(df[column].mean(), inplace=True)
        else:
            df[column].fillna(df[column].median(), inplace=True)

print(df.describe())