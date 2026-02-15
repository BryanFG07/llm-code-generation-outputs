import pandas as pd
import numpy as np

df = pd.read_csv("kc_house_data.csv")
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.columns:
    if df[col].isna().any():
        mean = df[col].mean()
        if mean == int(mean):
            df[col].fillna(int(mean), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)