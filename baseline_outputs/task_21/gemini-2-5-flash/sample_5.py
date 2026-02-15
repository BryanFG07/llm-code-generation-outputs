import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Count the number of houses with unique floor values
floor_counts = df['floors'].value_counts()

# Convert the Series into a DataFrame
floor_counts_df = floor_counts.reset_index()
floor_counts_df.columns = ['floors', 'count']

# Display the resulting DataFrame
print(floor_counts_df.to_markdown(index=False, numalign="left", stralign="left"))