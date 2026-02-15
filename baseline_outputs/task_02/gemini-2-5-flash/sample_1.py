import pandas as pd

df = pd.read_csv('kc_house_data.csv')
df['date'] = pd.to_datetime(df['date'])
print(df.dtypes)