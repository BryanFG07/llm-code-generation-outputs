import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for column in df.columns:
    if df[column].dtype in [np.int64, np.float64]:
        if df[column].dtype == np.int64 or df[column].mean().is_integer():
            fill_value = df[column].mean()
        else:
            fill_value = df[column].median()
        df[column].replace(np.nan, fill_value, inplace=True)