import pandas as pd

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0', 'date'], axis=1, inplace=True, errors='ignore')

corr_matrix = df.corr(numeric_only=True)
corr_with_price = corr_matrix['price'].drop('price')
most_corr_feature = corr_with_price.abs().idxmax()
print(most_corr_feature, corr_with_price[most_corr_feature])