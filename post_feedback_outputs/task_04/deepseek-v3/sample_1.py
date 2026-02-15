import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(include=['int64','float64']).columns:
    if df[column].isna().any():
        if df[column].mean() == int(df[column].mean()):
            df[column].replace(np.nan, df[column].mean(), inplace=True)
        else:
            df[column].replace(np.nan, df[column].median(), inplace=True)

print(df.describe())