import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.columns:
    if df[col].isna().sum() > 0:
        mean_val = df[col].mean()
        median_val = df[col].median()
        if mean_val == int(mean_val):
            df.fillna(mean_val, inplace=True)
        else:
            df.fillna(median_val, inplace=True)

print(df.describe())