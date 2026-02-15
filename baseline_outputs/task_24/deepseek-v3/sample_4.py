import pandas as pd

# Load data and select numeric columns
df = pd.read_csv('kc_house_data.csv')
numeric_df = df.select_dtypes(include=['int64', 'float64'])

# Calculate correlation matrix and extract price correlations
price_corr = numeric_df.corr()['price'].abs().sort_values(ascending=False)

# Remove price itself and display top correlations
top_corr = price_corr.drop('price').head(1)
print("Most correlated feature with price:")
print(top_corr)