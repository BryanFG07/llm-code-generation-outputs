import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for col in df.columns:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        median_val = df[col].median()
        if mean_val == int(mean_val):
            df[col].fillna(mean_val, inplace=True)
        else:
            df[col].fillna(median_val, inplace=True)

print(df.isnull().sum())