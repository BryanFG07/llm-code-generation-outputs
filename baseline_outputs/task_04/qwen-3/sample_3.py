import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for col in df.select_dtypes(include=[np.number]).columns:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        median_val = df[col].median()
        replace_value = int(mean_val) if isinstance(mean_val, np.integer) or mean_val.is_integer() else median_val
        df[col].replace(np.nan, replace_value, inplace=True)