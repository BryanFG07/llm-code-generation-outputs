import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for column in df.columns:
    if df[column].dtype in [np.int64, np.float64]:
        if df[column].isna().any():
            if df[column].mean() == int(df[column].mean()):
                df[column].fillna(int(df[column].mean()), inplace=True)
            else:
                df[column].fillna(df[column].median(), inplace=True)