import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.columns:
    if df[col].isna().any():
        mean = df[col].mean()
        if mean.is_integer():
            df[col].replace(np.nan, mean, inplace=True)
        else:
            median = df[col].median()
            df[col].replace(np.nan, median, inplace=True)