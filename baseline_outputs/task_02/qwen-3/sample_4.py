import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Use the describe method to get a statistical summary
print(df.describe())