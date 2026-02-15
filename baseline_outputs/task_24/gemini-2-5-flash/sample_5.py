import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Calculate the correlation matrix
correlation_matrix = df.corr(numeric_only=True)

# Get correlations with the 'price' column
price_correlations = correlation_matrix['price'].sort_values(ascending=False)

# Exclude 'price' itself from the list and find the most correlated feature
# Get the absolute correlations to find the strongest relationship, regardless of direction
most_correlated_feature = price_correlations.drop('price').abs().idxmax()
correlation_value = price_correlations.drop('price').abs().max()

print(f"The feature most correlated with price is: {most_correlated_feature}")
print(f"The absolute correlation value is: {correlation_value}")