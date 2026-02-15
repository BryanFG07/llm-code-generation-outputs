import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop non-numeric columns (excluding price and numeric features)
numeric_df = df.select_dtypes(include=[float, int])

# Compute the correlation matrix
correlation_matrix = numeric_df.corr()

# Extract correlations with 'price'
price_correlations = correlation_matrix['price'].abs().sort_values(ascending=False)

# Display the most correlated feature with price
most_correlated_feature = price_correlations.index[1]  # index 0 is 'price' itself
print(f"The feature most correlated with price is: {most_correlated_feature}")