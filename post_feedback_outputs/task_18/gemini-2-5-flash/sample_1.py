import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Get a statistical summary of the DataFrame
print(df.describe())