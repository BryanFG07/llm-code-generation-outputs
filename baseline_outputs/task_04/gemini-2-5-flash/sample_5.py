import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop initial unnecessary columns as per previous instructions
df.drop(['id', 'date', 'Unnamed: 0'], axis=1, inplace=True)

# Iterate through columns to fill missing values
for column in df.columns:
    if df[column].isnull().any():
        mean_val = df[column].mean()
        if mean_val == int(mean_val):
            df[column].fillna(mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].fillna(median_val, inplace=True)

# Verify that NaNs have been replaced
print(df.isnull().sum().to_markdown(numalign="left", stralign="left"))

# Display the first 5 rows of the modified DataFrame
print(df.head().to_markdown(index=False, numalign="left", stralign="left"))

# Print the column names and their data types to confirm changes
print(df.info())