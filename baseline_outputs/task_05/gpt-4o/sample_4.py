import pandas as pd

df = pd.read_csv("kc_house_data.csv")
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

floor_counts = df['floors'].value_counts().to_frame()
print(floor_counts)