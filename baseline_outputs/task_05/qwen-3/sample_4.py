import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove 'id' and 'Unnamed: 0' columns
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Count occurrences of unique 'floors' values and convert to DataFrame
floor_counts = df['floors'].value_counts().to_frame()

# Display the result
print(floor_counts)