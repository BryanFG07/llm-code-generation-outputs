import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Compute the correlation matrix
correlation_matrix = df.corr(numeric_only=True)

# Get the feature most correlated with 'price'
most_correlated = correlation_matrix['price'].drop('price').idxmax()

print(f"The feature most correlated with price is: {most_correlated}")