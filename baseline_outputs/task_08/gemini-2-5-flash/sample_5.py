import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop initial unnecessary columns
df.drop(['id', 'date', 'Unnamed: 0'], axis=1, inplace=True)

# Fill missing values in 'bedrooms' and 'bathrooms' with their respective means/medians
for column in ['bedrooms', 'bathrooms']:
    if df[column].isnull().any():
        mean_val = df[column].mean()
        if mean_val == int(mean_val):
            df[column].fillna(mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].fillna(median_val, inplace=True)

# Calculate the correlation matrix
correlation_matrix = df.corr()

# Get correlations with 'price'
price_correlations = correlation_matrix['price'].sort_values(ascending=False)

# Find the most correlated feature, excluding 'price' itself
# Convert to absolute values to find the strongest correlation regardless of direction
most_correlated_feature = price_correlations.drop('price').abs().idxmax()
max_correlation_value = price_correlations.drop('price').abs().max()

print(f"The feature most correlated with 'price' is '{most_correlated_feature}' with a correlation of {max_correlation_value:.4f}.")