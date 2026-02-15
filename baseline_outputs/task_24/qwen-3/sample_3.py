import pandas as pd

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

correlation_matrix = df.corr(numeric_only=True)
most_correlated = correlation_matrix['price'].abs().sort_values(ascending=False).index[1]
print(most_correlated)