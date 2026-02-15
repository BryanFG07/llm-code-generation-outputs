import pandas as pd

df = pd.read_csv('kc_house_data.csv')
correlation_matrix = df.corr(numeric_only=True)
price_correlations = correlation_matrix['price'].abs().sort_values(ascending=False)
print(price_correlations.head(2))