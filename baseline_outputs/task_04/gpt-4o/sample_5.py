import pandas as pd
import numpy as np

df = pd.read_csv("kc_house_data.csv")
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.columns:
    if df[col].isna().any():
        mean_val = df[col].mean()
        if float(mean_val).is_integer():
            df[col].replace(np.nan, mean_val, inplace=True)
        else:
            median_val = df[col].median()
            df[col].replace(np.nan, median_val, inplace=True)