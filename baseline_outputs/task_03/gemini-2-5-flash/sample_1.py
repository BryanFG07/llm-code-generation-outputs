import pandas as pd

df = pd.read_csv('kc_house_data.csv')
df['date'] = pd.to_datetime(df['date'])
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)
print(df.describe())