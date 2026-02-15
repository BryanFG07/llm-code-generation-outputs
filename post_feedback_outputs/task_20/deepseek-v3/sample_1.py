import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for col in df.select_dtypes(include=np.number).columns:
    if df[col].isna().any():
        col_mean = df[col].mean()
        if col_mean == int(col_mean):  # Check if mean is integer
            df[col].fillna(int(col_mean), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)