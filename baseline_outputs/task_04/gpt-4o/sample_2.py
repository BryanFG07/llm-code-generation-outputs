import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
for col in df.columns:
    if df[col].isna().any():
        m = df[col].mean()
        if m.is_integer():
            df[col].replace(np.nan, int(m), inplace=True)
        else:
            df[col].replace(np.nan, df[col].median(), inplace=True)