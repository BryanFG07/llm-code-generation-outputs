import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' as per Task 3
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values as per Task 4
for column in df.columns:
    if df[column].isnull().any():
        if pd.api.types.is_numeric_dtype(df[column]):
            mean_val = df[column].mean()
            if mean_val.is_integer():
                replacement_value = mean_val
            else:
                replacement_value = df[column].median()
            df[column].fillna(replacement_value, inplace=True)

# Calculate the correlation matrix
correlations = df.corr(numeric_only=True)['price']

# Find the feature with the highest absolute correlation to 'price', excluding 'price' itself
most_correlated_feature = correlations.abs().drop('price').idxmax()
highest_correlation_value = correlations[most_correlated_feature]

print(f"The feature most correlated with 'price' is '{most_correlated_feature}' with a correlation of {highest_correlation_value:.4f}.")