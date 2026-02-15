import pandas as pd

df = pd.read_csv('kc_house_data.csv')
floors_counts = df['floors'].value_counts().reset_index()
floors_counts.columns = ['floors', 'count']
print(floors_counts)