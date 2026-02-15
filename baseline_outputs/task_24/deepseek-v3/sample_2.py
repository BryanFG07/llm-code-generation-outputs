import pandas as pd

# Load the data
df = pd.read_csv('kc_house_data.csv')

# Calculate correlation matrix
corr_matrix = df.corr(numeric_only=True)

# Get correlations with 'price' and sort in descending order
price_correlations = corr_matrix['price'].sort_values(ascending=False)

# Display the top correlations
print(price_correlations.head())