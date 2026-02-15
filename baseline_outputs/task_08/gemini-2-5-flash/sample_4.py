import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop columns 'id' and 'Unnamed: 0' to maintain DataFrame state
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values for 'bedrooms' and 'bathrooms' to maintain DataFrame state
for column in df.columns:
    if pd.api.types.is_numeric_dtype(df[column]) and df[column].isnull().any():
        mean_val = df[column].mean()
        if float(mean_val).is_integer():
            df[column].replace(np.nan, mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].replace(np.nan, median_val, inplace=True)

# Calculate the correlation matrix
correlation_matrix = df.corr(numeric_only=True)

# Get correlations with 'price'
price_correlations = correlation_matrix['price'].abs().sort_values(ascending=False)

# Find the most correlated feature with 'price' (excluding 'price' itself)
most_correlated_feature = price_correlations.index[1] # [0] is 'price' itself
correlation_value = price_correlations.iloc[1]

print(f"The feature most correlated with price is: {most_correlated_feature}")
print(f"Its correlation value is: {correlation_value}")