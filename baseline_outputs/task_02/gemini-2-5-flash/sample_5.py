import pandas as pd

df = pd.read_csv('kc_house_data.csv')

df = df.drop(['id', 'date', 'Unnamed: 0'], axis=1)

print(df.describe().to_markdown(numalign="left", stralign="left"))