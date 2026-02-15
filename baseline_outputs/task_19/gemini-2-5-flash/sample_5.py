import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0'
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Get a statistical summary of the modified dataframe
print(df.describe().to_markdown(numalign="left", stralign="left"))