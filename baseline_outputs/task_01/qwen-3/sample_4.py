import pandas as pd

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Show the data types of each column
print(df.dtypes)