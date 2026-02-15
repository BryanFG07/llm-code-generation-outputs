import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' from axis 1, modifying the original dataframe directly
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Iterate through each column to replace missing values (from previous tasks)
for column in df.columns:
    if df[column].isnull().any():
        mean_value = df[column].mean()
        if mean_value == int(mean_value):
            df[column].fillna(mean_value, inplace=True)
        else:
            median_value = df[column].median()
            df[column].fillna(median_value, inplace=True)

# Calculate the correlation matrix
correlation_matrix = df.corr(numeric_only=True)

# Get correlations with 'price'
price_correlations = correlation_matrix['price'].sort_values(ascending=False)

# Find the most correlated feature, excluding 'price' itself
most_correlated_feature = price_correlations.drop('price').index[0]
correlation_value = price_correlations.drop('price').iloc[0]

print(f"The feature most correlated with 'price' is: '{most_correlated_feature}' with a correlation of {correlation_value:.4f}")