import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

for column in df.select_dtypes(exclude='object'):
    mean = df[column].mean()
    replacement_value = mean if mean.is_integer() else df[column].median()
    df[column].fillna(replacement_value, inplace=True)

print(df.isnull().sum())