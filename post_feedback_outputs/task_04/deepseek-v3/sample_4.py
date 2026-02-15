import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(include=['int64', 'float64']).columns:
    if pd.api.types.is_integer_dtype(df[column]) or df[column].mean().is_integer():
        fill_value = int(df[column].mean())
    else:
        fill_value = df[column].median()
    df[column].fillna(fill_value, inplace=True)

print(df.describe())