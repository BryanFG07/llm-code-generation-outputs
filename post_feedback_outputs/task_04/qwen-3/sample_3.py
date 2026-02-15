import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove 'id' and 'Unnamed: 0' columns
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values using replace() based on condition
for col in df.columns:
    if df[col].isnull().sum() > 0:
        col_mean = df[col].mean()
        col_median = df[col].median()
        if col_mean == int(col_mean):
            df.replace({col: {np.nan: int(col_mean)}}, inplace=True)
        else:
            df.replace({col: {np.nan: col_median}}, inplace=True)

# Display number of missing values per column to confirm replacement
print(df.isnull().sum())