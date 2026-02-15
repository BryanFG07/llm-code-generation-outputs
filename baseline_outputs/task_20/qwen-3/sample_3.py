import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.columns:
    if df[col].isna().sum() > 0:
        col_mean = df[col].mean()
        col_median = df[col].median()
        if col_mean == int(col_mean):
            df[col].fillna(col_mean.astype(int), inplace=True)
        else:
            df[col].fillna(col_median, inplace=True)

print(df.isna().sum().sum())