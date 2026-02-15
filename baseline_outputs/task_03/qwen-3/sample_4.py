import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove 'id' and 'Unnamed: 0' columns from the DataFrame
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Use the describe method to get a statistical summary
print(df.describe())