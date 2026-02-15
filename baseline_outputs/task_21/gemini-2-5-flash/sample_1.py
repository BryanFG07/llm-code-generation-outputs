import pandas as pd
import numpy as np

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

df = pd.read_csv('kc_house_data.csv')

df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(exclude='object'):
    mean_val = df[column].mean()
    replacement_value = mean_val if pd.isna(mean_val) or mean_val == int(mean_val) else df[column].median()
    df[column].fillna(replacement_value, inplace=True)

floor_counts = df['floors'].value_counts()
floor_counts_df = floor_counts.reset_index()
floor_counts_df.columns = ['floors', 'count']

print(floor_counts_df.to_markdown(index=False, numalign="left", stralign="left"))