import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for column in df.columns:
    if df[column].isna().any():
        if df[column].dtype in ['int64', 'float64']:
            if df[column].mean().is_integer():
                df[column].fillna(int(df[column].mean()), inplace=True)
            else:
                df[column].fillna(df[column].median(), inplace=True)

print(df.isna().sum())  # Verify no missing values remain