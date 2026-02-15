import pandas as pd

df = pd.read_csv('kc_house_data.csv')
numeric_df = df.select_dtypes(include=['int64', 'float64'])
correlations = numeric_df.corr()['price'].abs().sort_values(ascending=False)
most_correlated = correlations.index[1]  # [0] would be price itself
print(f"Most correlated feature with price: {most_correlated} (correlation: {correlations[1]:.3f})")