import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

print("Null values before replacement:")
print(df.isna().sum())

for column in df.select_dtypes(include=np.number).columns:
    col_mean = df[column].mean()
    if float(col_mean).is_integer():
        fill_value = int(col_mean)
    else:
        fill_value = df[column].median()
    df[column].replace(np.nan, fill_value, inplace=True)

print("\nNull values after replacement:")
print(df.isna().sum())