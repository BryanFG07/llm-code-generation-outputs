import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        mean_val = df[col].mean()
        if mean_val == int(mean_val):
            df[col].fillna(mean_val, inplace=True)
        else:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
print(df.isna().sum())
df2 = df.copy()