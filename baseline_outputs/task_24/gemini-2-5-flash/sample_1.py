import pandas as pd
import numpy as np

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

df = pd.read_csv('kc_house_data.csv')

df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(exclude='object'):
    mean_val = df[column].mean()
    replacement_value = mean_val if pd.isna(mean_val) or mean_val == int(mean_val) else df[column].median()
    df[column].fillna(replacement_value, inplace=True)

correlations = df.corr(numeric_only=True)['price'].abs().sort_values(ascending=False)

most_correlated_feature = correlations.index[1] # [0] will be 'price' itself
max_correlation_value = correlations.iloc[1]

print(f"The feature most correlated with price is '{most_correlated_feature}' with a correlation of {max_correlation_value:.4f}.")