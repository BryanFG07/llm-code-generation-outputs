import pandas as pd

df = pd.read_csv('kc_house_data.csv')
counts = df['floors'].value_counts().to_frame()
print(counts)