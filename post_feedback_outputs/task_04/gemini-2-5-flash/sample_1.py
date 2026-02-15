import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' as per Task 3
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values using the 'replace' method as requested
for column in df.columns:
    if df.dtypes[column] != 'object':
        mean_val = df[column].mean()
        if mean_val.is_integer():
            replacement_value = int(mean_val)
        else:
            replacement_value = df[column].median()
        df[column].replace(np.nan, replacement_value, inplace=True)

# Verify that missing values have been replaced
print(df.isnull().sum())