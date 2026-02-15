import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Count the number of houses with unique floor values
floor_counts = df['floors'].value_counts().reset_index()

# Convert the result into a DataFrame with appropriate column names
floor_counts.columns = ['floor_value', 'house_count']

# Display the resulting DataFrame
print(floor_counts)