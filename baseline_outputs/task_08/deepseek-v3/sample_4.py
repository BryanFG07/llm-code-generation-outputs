import pandas as pd

df = pd.read_csv('kc_house_data.csv')
numeric_df = df.select_dtypes(include=['int64', 'float64'])
correlation = numeric_df.corr()['price'].sort_values(ascending=False)
print(correlation.head(2))