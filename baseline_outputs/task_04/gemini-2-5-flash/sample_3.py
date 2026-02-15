import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' as per Task 3
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Iterate through each column to replace missing values
for column in df.columns:
    if df[column].isnull().any(): # Check if there are any NaN values in the column
        # Check if the column is numerical
        if pd.api.types.is_numeric_dtype(df[column]):
            mean_val = df[column].mean()
            median_val = df[column].median()

            if mean_val.is_integer():
                df[column].fillna(mean_val, inplace=True)
            else:
                df[column].fillna(median_val, inplace=True)

# Verify that missing values have been replaced
print(df.isnull().sum())