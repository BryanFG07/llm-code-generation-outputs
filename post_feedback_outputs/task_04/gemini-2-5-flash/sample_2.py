import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop columns 'id' and 'Unnamed: 0' as per previous tasks to maintain DataFrame state
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Iterate through columns to replace missing values
for column in df.columns:
    # Check if the column is numeric and has missing values
    if pd.api.types.is_numeric_dtype(df[column]) and df[column].isnull().any():
        mean_val = df[column].mean()
        if float(mean_val).is_integer():
            df[column].replace(np.nan, mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].replace(np.nan, median_val, inplace=True)

# Verify that there are no more missing values
# print(df.isnull().sum())
# print(df.head())