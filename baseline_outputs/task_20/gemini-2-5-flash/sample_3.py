import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Convert 'bedrooms' and 'bathrooms' to numeric, coercing errors to NaN
df['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce')
df['bathrooms'] = pd.to_numeric(df['bathrooms'], errors='coerce')

for column in df.columns:
    if df[column].isnull().any():
        if pd.api.types.is_numeric_dtype(df[column]):
            column_mean = df[column].mean()
            if column_mean == int(column_mean):
                df[column].fillna(column_mean, inplace=True)
            else:
                column_median = df[column].median()
                df[column].fillna(column_median, inplace=True)