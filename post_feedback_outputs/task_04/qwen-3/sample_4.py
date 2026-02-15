import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for column in df.columns:
    if df.dtypes[column] != 'object':
        mean = df[column].mean()
        if mean.is_integer():
            replacement_value = int(mean)
        else:
            replacement_value = df[column].median()
        df[column].replace(np.nan, replacement_value, inplace=True)

print(df.isnull().sum())