import pandas as pd

df = pd.read_csv('kc_house_data.csv')

# Remove specified columns with inplace=True
df.drop(['id', 'date', 'Unnamed: 0'], axis=1, inplace=True)

# Fill null values in 'bedrooms' and 'bathrooms' with their respective means
df['bedrooms'].fillna(df['bedrooms'].mean(), inplace=True)
df['bathrooms'].fillna(df['bathrooms'].mean(), inplace=True)

# Get statistical summary
print(df.describe().to_markdown(numalign="left", stralign="left"))