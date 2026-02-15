import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.columns:
    if df[column].dtype in ['int64', 'float64']:
        if df[column].dtype == 'int64' or df[column].mean().is_integer():
            fill_value = df[column].mean()
        else:
            fill_value = df[column].median()
        df[column].replace(np.nan, fill_value, inplace=True)

print(df.describe())