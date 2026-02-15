import pandas as pd

df = pd.read_csv("kc_house_data.csv")
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)
correlations = df.corr(numeric_only=True)['price'].drop('price')
most_correlated_feature = correlations.abs().idxmax()
print(most_correlated_feature)