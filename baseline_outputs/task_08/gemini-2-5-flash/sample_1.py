import pandas as pd
import numpy as np

df = pd.read_csv('kc_house_data.csv')
df['date'] = pd.to_datetime(df['date'])
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

columns_with_nan = ['bedrooms', 'bathrooms']
for col in columns_with_nan:
    col_mean = df[col].mean()
    col_median = df[col].median()
    if col_mean % 1 == 0:
        df[col].replace(np.nan, col_mean, inplace=True)
    else:
        df[col].replace(np.nan, col_median, inplace=True)

correlations = df.corr()['price'].sort_values(ascending=False)
correlations_without_price = correlations.drop('price')

most_correlated_feature = correlations_without_price.abs().idxmax()
correlation_value = correlations_without_price.loc[most_correlated_feature]

print(f"The feature most correlated with price is: '{most_correlated_feature}' with a correlation of {correlation_value:.4f}")