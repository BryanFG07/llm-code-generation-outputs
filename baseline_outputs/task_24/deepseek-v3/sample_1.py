import pandas as pd

# Load the data
df = pd.read_csv('kc_house_data.csv')

# Calculate correlation matrix for numerical features
corr_matrix = df.select_dtypes(include=['int64', 'float64']).corr()

# Find the feature with highest absolute correlation to price (excluding price itself)
price_corr = corr_matrix['price'].abs().sort_values(ascending=False)
most_correlated_feature = price_corr.index[1]  # index[0] is price itself
max_correlation = price_corr.iloc[1]

print(f"Most correlated feature with price: {most_correlated_feature} (correlation: {max_correlation:.3f})")