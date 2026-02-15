import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for col in df.columns:
    if df[col].isna().any():
        if np.issubdtype(df[col].dtype, np.integer):
            df[col].fillna(int(df[col].mean()), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)