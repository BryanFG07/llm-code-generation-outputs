import pandas as pd

df = pd.read_csv('kc_house_data.csv')
correlation_with_price = df.corr(numeric_only=True)['price'].sort_values(ascending=False)
most_correlated_feature = correlation_with_price.index[1]  # Exclude 'price' itself
print(f"The feature most correlated with price is: {most_correlated_feature}")