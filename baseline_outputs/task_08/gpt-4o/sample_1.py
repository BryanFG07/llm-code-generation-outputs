import pandas as pd

df = pd.read_csv('kc_house_data.csv')
corr_matrix = df.corr(numeric_only=True)
most_correlated_feature = corr_matrix['price'].drop('price').idxmax()
print(most_correlated_feature, corr_matrix.loc[most_correlated_feature, 'price'])