import pandas as pd
import numpy as np

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

df = pd.read_csv('kc_house_data.csv')

df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.columns:
    if df[column].isnull().any():
        mean_val = df[column].mean()
        median_val = df[column].median()

        if pd.isna(mean_val):
            continue

        if mean_val == int(mean_val):
            df[column].fillna(mean_val, inplace=True)
        else:
            df[column].fillna(median_val, inplace=True)

print(df.isnull().sum().to_markdown(numalign="left", stralign="left"))