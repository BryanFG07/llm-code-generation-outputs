import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')

df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.columns:
    if df[column].isnull().any():
        mean_val = df[column].mean()
        if mean_val == int(mean_val):
            df[column].fillna(mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].fillna(median_val, inplace=True)

# Calculate correlations with 'price' and take absolute values
correlations = df.corr()['price'].abs().sort_values(ascending=False)

# Print all correlations for verification
print("Absolute correlations with 'price' (sorted descending):")
print(correlations)

# Get the most correlated feature (excluding 'price' itself)
# The first element after sorting will be 'price' with 1.0 correlation, so we take the second
most_correlated_feature = correlations.index[1]
correlation_value = correlations.iloc[1]

print(f"\nThe feature most correlated with 'price' is '{most_correlated_feature}' with an absolute correlation of {correlation_value:.4f}.")