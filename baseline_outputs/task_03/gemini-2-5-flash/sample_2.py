import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop the specified columns inplace
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Get the statistical summary of the modified DataFrame
print(df.describe().to_markdown(numalign="left", stralign="left"))