import pandas as pd

df = pd.read_csv('kc_house_data.csv')
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Count unique floor values
floor_counts = df['floors'].value_counts().reset_index()
floor_counts.columns = ['floors', 'count']

print(floor_counts)