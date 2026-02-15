import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' from axis 1, modifying the original dataframe directly
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Iterate through each column to replace missing values
for column in df.columns:
    if df[column].isnull().any():
        mean_value = df[column].mean()
        if mean_value == int(mean_value):
            df[column].fillna(mean_value, inplace=True)
        else:
            median_value = df[column].median()
            df[column].fillna(median_value, inplace=True)

# Count the number of houses with unique floor values
floor_counts = df['floors'].value_counts()

# Convert the Series into a DataFrame
floor_counts_df = floor_counts.reset_index()
floor_counts_df.columns = ['Floors', 'Number of Houses']

# Print the DataFrame
print(floor_counts_df.to_markdown(index=False, numalign="left", stralign="left"))