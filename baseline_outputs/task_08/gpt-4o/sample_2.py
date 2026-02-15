import pandas as pd

df = pd.read_csv('kc_house_data.csv')
corr_with_price = df.corr()['price'].drop('price')
most_corr_feature = corr_with_price.abs().idxmax()
print(most_corr_feature, corr_with_price[most_corr_feature])