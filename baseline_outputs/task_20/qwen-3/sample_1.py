import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' if they exist
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)

# Replace missing values with mean or median
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if (df[col].mean() % 1 == 0):
            df[col].fillna(df[col].mean(), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

# Display the count of missing values after replacement
print(df.isnull().sum())