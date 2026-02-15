import pandas as pd

df = pd.read_csv('kc_house_data.csv')
df.drop(columns=['id', 'Unnamed: 0'], inplace=True)
print(df.describe())