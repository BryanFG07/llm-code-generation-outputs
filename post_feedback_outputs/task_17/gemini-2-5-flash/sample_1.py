import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Fill missing values in 'bedrooms' with the median
df['bedrooms'].fillna(df['bedrooms'].median(), inplace=True)

# Fill missing values in 'bathrooms' with the median
df['bathrooms'].fillna(df['bathrooms'].median(), inplace=True)

# Show the data types of each column
print(df.dtypes.to_markdown(numalign="left", stralign="left"))