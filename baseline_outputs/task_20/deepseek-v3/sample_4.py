import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for col in df.columns:
    if df[col].dtype in [np.int64, np.float64]:
        if df[col].dtype == np.int64 and not np.isnan(df[col].mean()):
            df[col].fillna(int(df[col].mean()), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

print(df.isnull().sum())  # Verify no missing values remain