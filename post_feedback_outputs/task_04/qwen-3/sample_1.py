import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        col_mean = df[col].mean()
        if col_mean == int(col_mean):
            df[col].fillna(col_mean, inplace=True)
        else:
            col_median = df[col].median()
            df[col].fillna(col_median, inplace=True)
print(df.isna().sum())