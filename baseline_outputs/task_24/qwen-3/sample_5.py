import pandas as pd

df = pd.read_csv('kc_house_data.csv')

# Select only numerical columns to compute correlations
numeric_df = df.select_dtypes(include=['number'])

# Compute correlation matrix
correlation_matrix = numeric_df.corr()

# Get the feature most positively and most negatively correlated with 'price'
most_correlated = correlation_matrix['price'].sort_values(ascending=False)
top_positive = most_correlated.index[1]  # highest positive correlation
top_negative = most_correlated.index[-1]  # highest negative correlation (if any)

print(f"Feature most positively correlated with price: {top_positive} ({most_correlated[top_positive]:.2f})")
print(f"Feature most negatively correlated with price: {top_negative} ({most_correlated[top_negative]:.2f})")