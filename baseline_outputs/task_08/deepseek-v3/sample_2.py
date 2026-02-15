import pandas as pd

df = pd.read_csv('kc_house_data.csv')
numeric_df = df.select_dtypes(include=['float64', 'int64'])
correlation = numeric_df.corr()['price'].abs().sort_values(ascending=False)
most_correlated = correlation.index[1]  # index[0] is price itself
print(f"The feature most correlated with price is: {most_correlated}")
print(f"Correlation coefficient: {correlation[1]:.3f}")