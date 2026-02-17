import pandas as pd
df = pd.read_csv('kc_house_data.csv')
floors_count = df['floors'].value_counts().to_frame().reset_index()
floors_count.columns = ['floor', 'count']
print(floors_count)
