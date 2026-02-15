import pandas as pd

# Load data and drop unnecessary columns
df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Calculate correlation matrix
correlation_matrix = df.corr()

# Extract correlations with price and sort them
price_correlations = correlation_matrix['price'].abs().sort_values(ascending=False)

# Get the feature most correlated with price (excluding price itself)
most_correlated_feature = price_correlations.index[1]

print(f"The feature most correlated with price is: {most_correlated_feature}")