import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Fill missing values in 'bedrooms' with the median (from previous turns)
df['bedrooms'].fillna(df['bedrooms'].median(), inplace=True)

# Fill missing values in 'bathrooms' with the median (from previous turns)
df['bathrooms'].fillna(df['bathrooms'].median(), inplace=True)

# Get a statistical summary of the DataFrame
print(df.describe().to_markdown(numalign="left", stralign="left"))