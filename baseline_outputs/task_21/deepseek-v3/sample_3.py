import pandas as pd

df = pd.read_csv('kc_house_data.csv')
floor_counts = df['floors'].value_counts().reset_index()
floor_counts.columns = ['floors', 'count']
print(floor_counts)