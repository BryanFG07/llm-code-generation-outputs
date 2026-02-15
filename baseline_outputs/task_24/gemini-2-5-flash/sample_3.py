import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Preprocessing steps from previous tasks
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)
df['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce')
df['bathrooms'] = pd.to_numeric(df['bathrooms'], errors='coerce')

for column in df.columns:
    if df[column].isnull().any():
        if pd.api.types.is_numeric_dtype(df[column]):
            column_mean = df[column].mean()
            if column_mean == int(column_mean):
                df[column].fillna(column_mean, inplace=True)
            else:
                column_median = df[column].median()
                df[column].fillna(column_median, inplace=True)

# Calculate the correlation matrix
correlation_matrix = df.corr(numeric_only=True)

# Get correlations with 'price'
price_correlations = correlation_matrix['price'].abs().sort_values(ascending=False)

# Exclude 'price' itself from the list
most_correlated_feature = price_correlations.index[1] # [1] because [0] will be 'price' itself
correlation_value = price_correlations.iloc[1]

print(f"The feature most correlated with 'price' is: {most_correlated_feature}")
print(f"Correlation value: {correlation_value}")