import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop the specified columns (Task 3)
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Impute missing values (Task 4)
mean_bedrooms = df['bedrooms'].mean()
if mean_bedrooms == int(mean_bedrooms):
    df['bedrooms'].replace(np.nan, mean_bedrooms, inplace=True)
else:
    median_bedrooms = df['bedrooms'].median()
    df['bedrooms'].replace(np.nan, median_bedrooms, inplace=True)

mean_bathrooms = df['bathrooms'].mean()
if mean_bathrooms == int(mean_bathrooms):
    df['bathrooms'].replace(np.nan, mean_bathrooms, inplace=True)
else:
    median_bathrooms = df['bathrooms'].median()
    df['bathrooms'].replace(np.nan, median_bathrooms, inplace=True)

# Calculate the correlation with 'price' (Task 8)
correlation_with_price = df.corr()['price'].sort_values(ascending=False)

# Exclude 'price' itself and find the highest absolute correlation
# The 'price' column will always have a correlation of 1 with itself, so we exclude it
# and then find the maximum absolute correlation from the rest.
# The index will give us the feature name.
most_correlated_feature = correlation_with_price.drop('price').abs().idxmax()
correlation_value = correlation_with_price[most_correlated_feature]

print(f"Most correlated feature with price: {most_correlated_feature}")
print(f"Correlation value: {correlation_value}")